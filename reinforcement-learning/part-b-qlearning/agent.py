from env import HighwayEnv
import time as time_module
import random
from math import exp


class Agent:
    """
    Model-based Reinforcement Learning agent.
    Learns empirical transition dynamics T(s,a,s') and rewards R(s,a) from interaction samples,
    solved via real-time Q-value iteration and state abstraction.
    """
    NA = 5

    def __init__(self, env: HighwayEnv, discount_factor=0.99):
        self.env = env
        self.gamma = discount_factor
        self.eps0, self.eps_min, self.eps_k = 1.0, 0.02, 4.0
        self.K = 30
        
        # Abstract state space: speed (4) * own_dist (5) * left_dist (6) * right_dist (6) = 720 states
        self.num_states = 4 * 5 * 6 * 6
        n_sa = self.num_states * self.NA
        
        self.Q = [0.0] * n_sa
        self.V = [0.0] * self.num_states
        self.cnt = [0] * n_sa
        self.rsum = [0.0] * n_sa
        self.trans = [None] * n_sa
        self.scnt = [0] * self.num_states
        self.vis = []
        self.ptr = 0

    def _key(self, speed, lane, d):
        # Extract relative local state (speed, own lane, left lane, right lane)
        own = d[lane]
        left = d[lane - 1] if lane > 0 else 5
        right = d[lane + 1] if lane < 3 else 5
        return ((speed * 5 + own) * 6 + left) * 6 + right

    @staticmethod
    def _heuristic(speed, lane, d):
        # Safe driving heuristic fallback for unvisited states
        own = d[lane]
        if own == 0 or own >= 3:
            return 0 if speed < 3 else 4
        def rank(x):
            return 5 if x == 0 else x
        best, best_a = rank(own), 1
        if lane > 0 and rank(d[lane - 1]) > best:
            best, best_a = rank(d[lane - 1]), 3
        if lane < 3 and rank(d[lane + 1]) > best:
            best, best_a = rank(d[lane + 1]), 2
        return best_a

    def _backup(self, sa):
        # Single Bellman expectation backup on empirical model
        n = self.cnt[sa]
        V = self.V
        acc = 0.0
        for s2, c in self.trans[sa].items():
            acc += c * V[s2]
        q = (self.rsum[sa] + self.gamma * acc) / n
        old = self.Q[sa]
        self.Q[sa] = q
        s = sa // 5
        b = s * 5
        Q = self.Q
        V[s] = max(Q[b], Q[b + 1], Q[b + 2], Q[b + 3], Q[b + 4])
        return abs(q - old)

    def _record(self, sa, r, s2):
        # Record sample transition into empirical model
        if self.cnt[sa] == 0:
            self.vis.append(sa)
            self.trans[sa] = {}
        self.cnt[sa] += 1
        self.rsum[sa] += r
        self.scnt[sa // 5] += 1
        if s2 >= 0:  # s2 < 0 denotes terminal collision state
            t = self.trans[sa]
            t[s2] = t.get(s2, 0) + 1
        self._backup(sa)

    def _plan(self, k):
        # Interleaved Dyna-style planning updates
        vis = self.vis
        n = len(vis)
        if n == 0:
            return
        backup = self._backup
        p = self.ptr
        for _ in range(k):
            if p >= n:
                p = 0
            backup(vis[p])
            p += 1
        self.ptr = p

    def learn_policy(self, time):
        """
        Train the model-based RL agent using simulator rollouts and planning sweeps.
        """
        start = time_module.time()
        deadline = time - max(0.5, 0.02 * time)
        interact_deadline = deadline - min(1.0, 0.05 * time)
        gamma = self.gamma
        rnd, rndint = random.random, random.randrange
        env, Q, scnt = self.env, self.Q, self.scnt
        key, heur, record, plan, K = self._key, self._heuristic, self._record, self._plan, self.K
        eps = self.eps0
        steps = 0
        
        while time_module.time() - start < interact_deadline:
            speed, lane, d = env.reset()
            k = key(speed, lane, d)
            pend_sa, pend_r = -1, 0.0
            
            while not env.done:
                steps += 1
                if steps & 63 == 0:
                    el = time_module.time() - start
                    if el >= interact_deadline:
                        break
                    eps = self.eps_min + (self.eps0 - self.eps_min) * exp(-self.eps_k * el / interact_deadline)
                
                # Action selection: epsilon-greedy -> heuristic fallback -> argmax Q
                if rnd() < eps:
                    a = rndint(5)
                elif scnt[k] == 0:
                    a = heur(speed, lane, d)
                else:
                    base = k * 5
                    bv, a = Q[base], 0
                    for j in range(1, 5):
                        if Q[base + j] > bv:
                            bv, a = Q[base + j], j
                            
                ns, r, done = env.step(a)
                
                # Handle 1-step delayed collision reporting
                if done and r < -1.0:
                    if pend_sa >= 0:
                        record(pend_sa, pend_r + gamma * r, -1)
                        plan(K)
                    break
                    
                nspeed, nlane, nd = ns
                nk = key(nspeed, nlane, nd)
                if pend_sa >= 0:
                    record(pend_sa, pend_r, k)
                    plan(K)
                    
                sa = k * 5 + a
                if done:  # 1000-step horizon cutoff (bootstrap)
                    record(sa, r, nk)
                    plan(K)
                    break
                    
                pend_sa, pend_r = sa, r
                k = nk
                speed, lane, d = nspeed, nlane, nd
                
        # Final Value Iteration sweep over all visited states
        end = start + deadline
        vis, backup = self.vis, self._backup
        while time_module.time() < end:
            md = 0.0
            for sa in vis:
                dl = backup(sa)
                if dl > md:
                    md = dl
            if md < 1e-6:
                break

    def get_action(self, speed, lane, min_dist):
        """
        Select best action for given observation in O(1) time.
        """
        k = self._key(speed, lane, min_dist)
        if self.scnt[k] == 0:
            return self._heuristic(speed, lane, min_dist)
        base = k * 5
        best_a, best_v = -1, -1e18
        for j in range(5):
            v = self.Q[base + j] if self.cnt[base + j] > 0 else 0.0
            if v > best_v:
                best_v, best_a = v, j
        return best_a