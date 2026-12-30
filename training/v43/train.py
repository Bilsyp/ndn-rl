"""train.py — training PPO V43 (hyperparameter PPO identik V42)."""
import json
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from . import config as cfg
from .environment import AbrEnvV43
from .evaluate import run_episode, summarize, trace_offsets
from .media_assets import MediaAssets
from .network import check_disjoint, load_traces


VAL_SCENARIOS = [("3.5", 3.5), ("stress_1.5", 1.5), ("stress_0.8", 0.8)]
VAL_OFFSETS = 2
VAL_EVAL_FREQ = 50_000          # langkah training total antar evaluasi validasi


class FixedGridEval(BaseCallback):
    """
    Pemilihan best model dengan grid validasi TETAP: semua validation_traces x VAL_SCENARIOS x VAL_OFFSETS,
    playback penuh dari startup, aksi deterministik, reward = QoE linear (summarize). Setiap checkpoint diuji
    pada episode yang persis sama, jadi selisih skor = selisih model, bukan selisih soal.
    (EvalCallback bawaan memilih trace/skala/offset secara acak dan urutan acaknya terus berjalan.)
    """

    def __init__(self, val_traces, gov_mode, rebuf_penalty, best_dir, log_path, eval_freq=VAL_EVAL_FREQ):
        super().__init__()
        self.val_traces, self.rebuf_penalty = val_traces, rebuf_penalty
        self.best_dir, self.log_path, self.eval_freq = best_dir, log_path, eval_freq
        self.env = AbrEnvV43(val_traces, gov_mode=gov_mode, reward_mode="r1", episode_mode="full",
                             rebuf_penalty=rebuf_penalty)
        self.best = -float("inf")
        self.last_eval = 0
        os.makedirs(best_dir, exist_ok=True)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as f:
            f.write("timesteps,qoe,stall_s,n_episodes,best\n")

    def grid_score(self):
        qoe, stall, n = [], [], 0
        for ti, (_, raw) in enumerate(self.val_traces):
            for _, mean in VAL_SCENARIOS:
                for t0 in trace_offsets(len(raw), VAL_OFFSETS):
                    df = run_episode(self.env, lambda obs, env: int(self.model.predict(obs, deterministic=True)[0]),
                                     ti, mean, "scaled", start_t=t0)
                    m = summarize(df, self.rebuf_penalty)
                    qoe.append(m["qoe"]); stall.append(m["total_stall_s"]); n += 1
        return sum(qoe) / n, sum(stall) / n, n

    def _on_step(self):
        if self.num_timesteps - self.last_eval < self.eval_freq:
            return True
        self.last_eval = self.num_timesteps
        qoe, stall, n = self.grid_score()
        improved = qoe > self.best
        if improved:
            self.best = qoe
            self.model.save(os.path.join(self.best_dir, "best_model"))
        with open(self.log_path, "a") as f:
            f.write(f"{self.num_timesteps},{qoe:.5f},{stall:.4f},{n},{int(improved)}\n")
        if self.verbose:
            print(f"[val-grid] t={self.num_timesteps:,} qoe={qoe:.4f} stall={stall:.2f}s n={n} best={self.best:.4f}")
        return True


def run_dir(variant, reward, seed):
    return os.path.join(cfg.MODEL_ROOT, cfg.run_name(variant, reward, seed))


def contract_dict(variant, reward, seed, assets, rebuf_penalty, veto_penalty):
    return {
        "model_version": cfg.run_name(variant, reward, seed), "base_version": cfg.BASE_VERSION,
        "family": cfg.MODEL_VERSION, "variant": variant, "reward": reward, "seed": seed,
        "deploy_governor": cfg.VARIANTS[variant],
        "ladder_mbps_nominal": [float(x) for x in assets.nominal_mbps],
        "levels": cfg.LEVELS, "mpd_id_by_action": assets.id_by_action,
        "num_actions": cfg.NUM_ACTIONS, "obs_order": cfg.OBS_ORDER, "obs_dim": cfg.OBS_DIM,
        "obs_normalization": "none", "buffer_cap_s": cfg.BUFFER_CAP, "scale_target_mbps": cfg.SCALE_TARGET_MBPS,
        "num_segments": assets.num_segments, "include_audio": assets.include_audio,
        "qoe": {"rebuf_penalty": rebuf_penalty, "smooth_penalty": cfg.SMOOTH_PENALTY},
        "veto_penalty_in_reward": veto_penalty or reward == "r0",
        "note": "Governor: algoritma & threshold = V42; ladder = nominal MPD (bukan 0.55..3.4).",
    }


def _make_env(traces, rank, log_dir, seed, **kw):
    def _init():
        env = Monitor(AbrEnvV43(traces, **kw), os.path.join(log_dir, f"train_{rank}"))
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init


def train_one(variant, reward, seed, steps=cfg.TOTAL_STEPS, rebuf_penalty=cfg.REBUF_PENALTY,
              veto_penalty=False, r2_weight=cfg.R2_BUFFER_WEIGHT, force=False, num_cpu=cfg.NUM_CPU):
    rn = cfg.run_name(variant, reward, seed)
    mdir = run_dir(variant, reward, seed)
    final = os.path.join(mdir, "final")
    if os.path.exists(final + ".zip") and not force:
        print(f"{rn} sudah ada, dilewati (--force untuk melatih ulang).")
        return
    gov_mode = cfg.VARIANTS[variant]
    log_dir = os.path.join(cfg.LOG_ROOT, rn)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)
    set_random_seed(seed)

    sizes = check_disjoint()                      # train / validation / test tidak boleh bocor
    train_traces = load_traces(cfg.TRAIN_DIR)
    val_traces = load_traces(cfg.VAL_DIR)
    if len(train_traces) < 2:
        raise RuntimeError(f"Trace training kurang di {cfg.TRAIN_DIR} (folder di-gitignore, taruh trace Mahimahi di sana)")
    if not val_traces:
        raise RuntimeError(f"Trace validasi kosong di {cfg.VAL_DIR}: V43 tidak lagi memotong validasi dari train")
    print(f"Split eksplisit: {sizes} (manifest: {cfg.SPLIT_MANIFEST}, ada={os.path.exists(cfg.SPLIT_MANIFEST)})")
    assets = MediaAssets()

    env_kw = dict(gov_mode=gov_mode, reward_mode=reward, rebuf_penalty=rebuf_penalty,
                  veto_penalty=veto_penalty, r2_weight=r2_weight)
    venv = SubprocVecEnv([_make_env(train_traces, i, log_dir, seed, **env_kw) for i in range(num_cpu)])
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=cfg.GAMMA)

    callbacks = [
        # Validasi SELALU memakai QoE linear (= r1) pada grid tetap, supaya "best model" dipilih dengan metrik dan
        # soal yang sama untuk semua kandidat reward/checkpoint.
        FixedGridEval(val_traces, gov_mode, rebuf_penalty, os.path.join(mdir, "best"),
                      os.path.join(log_dir, "val_grid.csv"), eval_freq=VAL_EVAL_FREQ),
        CheckpointCallback(save_freq=max(cfg.CHECKPOINT_EVERY // num_cpu, 1), save_path=os.path.join(mdir, "ckpt")),
    ]
    print("=" * 64)
    print(f"  ABR PPO {cfg.MODEL_VERSION} | {variant} (governor={gov_mode}) | reward {reward} | seed {seed}")
    print(f"  Trace: {len(train_traces)} train | {len(val_traces)} val | val grid {len(val_traces)}x{len(VAL_SCENARIOS)}x{VAL_OFFSETS} | steps {steps:,} | env paralel {num_cpu}")
    print("=" * 64)

    model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=2048, batch_size=256, n_epochs=10,
                gamma=cfg.GAMMA, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, seed=seed,
                verbose=1, tensorboard_log=log_dir)
    model.learn(total_timesteps=steps, callback=callbacks, tb_log_name=rn, progress_bar=True)
    model.save(final)
    venv.save(os.path.join(mdir, "vecnormalize.pkl"))
    with open(os.path.join(mdir, "contract.json"), "w") as f:
        json.dump(contract_dict(variant, reward, seed, assets, rebuf_penalty, veto_penalty), f, indent=2)
    venv.close()
    print(f"{rn} selesai -> {final}.zip")
