"""
Training PPO multi-proses (adaptasi train.py Pensieve-PPO; algoritma di ppo2.py TIDAK diubah).

Beda dari aslinya:
  * Semua konstanta dari config.py; path absolut, output per seed di models/pensieve_s<seed>/.
  * Evaluasi berkala dipanggil langsung (test.evaluate_model) alih-alih os.system('python test.py'),
    memakai argmax dan 5 skenario rata-rata trace.
  * best.pth dipilih dari trace VALIDASI (potongan folder train), bukan trace test seperti aslinya,
    supaya angka akhir di test.py tidak bias.
  * --seed, --epochs, --agents, --resume lewat command line.

Pakai:
    python train.py --seed 42
    python train.py --seed 42 --epochs 200 --agents 2      # smoke test
"""
import argparse
import multiprocessing as mp
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch

import config as cfg
import core
import ppo2 as network
from env import ABREnv


def model_dir(seed):
    return os.path.join(cfg.MODELS_DIR, f"pensieve_s{seed}")


def central_agent(args, val_traces, net_params_queues, exp_queues):
    import test as evaluator            # import di sini: proses anak tidak memuat ulang saat spawn
    torch.set_num_threads(1)
    out_dir = model_dir(args.seed)
    os.makedirs(out_dir, exist_ok=True)

    actor = network.Network(state_dim=cfg.S_DIM, action_dim=cfg.A_DIM, learning_rate=cfg.ACTOR_LR_RATE)
    if args.resume:
        actor.load_model(args.resume)
        print("Model restored:", args.resume)

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(cfg.LOG_DIR, f"pensieve_s{args.seed}"))
    except ImportError:
        print("tensorboard tidak terpasang, log scalar dilewati")

    best = -np.inf
    log = open(os.path.join(out_dir, "eval_log.tsv"), "w")
    log.write("epoch\tmean_qoe\n")

    for epoch in range(args.epochs):
        params = actor.get_network_params()
        for q in net_params_queues:
            q.put(params)

        s, a, p, r = [], [], [], []
        for q in exp_queues:
            s_, a_, p_, r_ = q.get()
            s += s_; a += a_; p += p_; r += r_
        actor.train(np.stack(s, axis=0), np.vstack(a), np.vstack(p), np.vstack(r), epoch)

        if epoch % args.save_interval == 0:
            path = os.path.join(out_dir, f"nn_model_ep_{epoch}.pth")
            actor.save_model(path)
            qoe, _ = evaluator.evaluate_model(path, val_traces)
            log.write(f"{epoch}\t{qoe:.4f}\n"); log.flush()
            print(f"[epoch {epoch}] QoE validasi (argmax, rata-rata 5 skenario) = {qoe:.4f}", flush=True)
            if qoe > best:
                best = qoe
                actor.save_model(os.path.join(out_dir, "best.pth"))
            if writer:
                writer.add_scalar("Entropy Weight", actor._entropy_weight, epoch)
                writer.add_scalar("Validation QoE", qoe, epoch)
                writer.flush()

    actor.save_model(os.path.join(out_dir, "final.pth"))
    log.close()


def agent(agent_id, args, traces, net_params_queue, exp_queue):
    torch.set_num_threads(1)
    env = ABREnv(args.seed * 1000 + agent_id, traces)
    actor = network.Network(state_dim=cfg.S_DIM, action_dim=cfg.A_DIM, learning_rate=cfg.ACTOR_LR_RATE)
    actor.set_network_params(net_params_queue.get())

    for _ in range(args.epochs):
        obs = env.reset()
        s_batch, a_batch, p_batch, r_batch = [], [], [], []
        done = False
        for _step in range(cfg.TRAIN_SEQ_LEN):
            s_batch.append(obs)
            action_prob = actor.predict(np.reshape(obs, (1, cfg.S_INFO, cfg.S_LEN)))
            noise = np.random.gumbel(size=len(action_prob))      # sampling dari pi (trik Gumbel)
            bit_rate = int(np.argmax(np.log(action_prob) + noise))
            obs, rew, done, _info = env.step(bit_rate)
            action_vec = np.zeros(cfg.A_DIM)
            action_vec[bit_rate] = 1
            a_batch.append(action_vec); r_batch.append(rew); p_batch.append(action_prob)
            if done:
                break
        v_batch = actor.compute_v(s_batch, a_batch, r_batch, done)
        exp_queue.put([s_batch, a_batch, p_batch, v_batch])
        actor.set_network_params(net_params_queue.get())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=cfg.RANDOM_SEED)
    ap.add_argument("--epochs", type=int, default=cfg.TRAIN_EPOCH)
    ap.add_argument("--agents", type=int, default=cfg.NUM_AGENTS)
    ap.add_argument("--save-interval", type=int, default=cfg.MODEL_SAVE_INTERVAL)
    ap.add_argument("--traces", default=cfg.TRAIN_TRACES)
    ap.add_argument("--resume", default=None, help="path .pth untuk lanjut training")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    train_traces, val_traces = core.split_traces(core.load_trace(args.traces))
    print(f"seed {args.seed} | trace: {len(train_traces)} train, {len(val_traces)} validasi | "
          f"{args.agents} agent, {args.epochs} epoch", flush=True)

    net_params_queues = [mp.Queue(1) for _ in range(args.agents)]
    exp_queues = [mp.Queue(1) for _ in range(args.agents)]
    coordinator = mp.Process(target=central_agent, args=(args, val_traces, net_params_queues, exp_queues))
    coordinator.start()
    agents = [mp.Process(target=agent, args=(i, args, train_traces, net_params_queues[i], exp_queues[i]), daemon=True)
              for i in range(args.agents)]
    for p in agents:
        p.start()
    coordinator.join()


if __name__ == "__main__":
    main()
