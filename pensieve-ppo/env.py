"""State dan reward Pensieve (adaptasi env.py Pensieve-PPO): state 6x8, aksi diskrit = level bitrate."""
import numpy as np

import config as cfg
import core


def build_state(prev_state, bit_rate, buffer_s, video_chunk_size, delay_ms,
                next_video_chunk_sizes, video_chunk_remain, total_chunks):
    """Geser riwayat satu langkah lalu isi kolom terakhir. Dipakai env, test, dan (nanti) client."""
    state = np.roll(prev_state, -1, axis=1)
    state[0, -1] = cfg.VIDEO_BIT_RATE[bit_rate] / float(max(cfg.VIDEO_BIT_RATE))
    state[1, -1] = buffer_s / cfg.BUFFER_NORM_FACTOR
    state[2, -1] = float(video_chunk_size) / float(delay_ms) / cfg.M_IN_K       # KB per ms
    state[3, -1] = float(delay_ms) / cfg.M_IN_K / cfg.BUFFER_NORM_FACTOR
    state[4, :cfg.A_DIM] = np.array(next_video_chunk_sizes) / cfg.M_IN_K / cfg.M_IN_K  # MB
    state[5, -1] = min(video_chunk_remain, total_chunks) / float(total_chunks)
    return state


def reward_fn(bit_rate, last_bit_rate, rebuf_s):
    return (cfg.VIDEO_BIT_RATE[bit_rate] / cfg.M_IN_K
            - cfg.REBUF_PENALTY * rebuf_s
            - cfg.SMOOTH_PENALTY * abs(cfg.VIDEO_BIT_RATE[bit_rate]
                                       - cfg.VIDEO_BIT_RATE[last_bit_rate]) / cfg.M_IN_K)


class ABREnv:
    def __init__(self, random_seed=cfg.RANDOM_SEED, traces=None):
        np.random.seed(random_seed)
        if traces is None:
            traces = core.load_trace(cfg.TRAIN_TRACES)
        self.net_env = core.Environment(traces, random_seed=random_seed)
        self.total_chunks = self.net_env.total_chunks
        self.last_bit_rate = cfg.DEFAULT_QUALITY
        self.state = np.zeros((cfg.S_INFO, cfg.S_LEN))

    def seed(self, num):
        np.random.seed(num)

    def _observe(self, bit_rate):
        (delay, sleep_time, buffer_s, rebuf, chunk_size, next_sizes,
         end_of_video, remain) = self.net_env.get_video_chunk(bit_rate)
        self.state = build_state(self.state, bit_rate, buffer_s, chunk_size, delay,
                                 next_sizes, remain, self.total_chunks)
        return rebuf, end_of_video

    def reset(self):
        self.last_bit_rate = cfg.DEFAULT_QUALITY
        self.state = np.zeros((cfg.S_INFO, cfg.S_LEN))
        self._observe(self.last_bit_rate)
        return self.state

    def step(self, action):
        bit_rate = int(action)
        rebuf, end_of_video = self._observe(bit_rate)
        reward = reward_fn(bit_rate, self.last_bit_rate, rebuf)
        self.last_bit_rate = bit_rate
        return self.state, reward, end_of_video, {"bitrate": cfg.VIDEO_BIT_RATE[bit_rate], "rebuffer": rebuf}
