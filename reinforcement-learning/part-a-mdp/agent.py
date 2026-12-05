import numpy as np
import time

class Agent:

    def __init__(self, layout_file, prob_file):
        """
        Initialize the agent with layout and transition probabilities.
        """
        self.layout_file = layout_file
        self.prob_file = prob_file
        # action that can be taken 0 ->UP, 1 ->DOWN, 2 ->LEFT, 3 ->RIGHT
        self._action_delta = [[1, 0], [-1, 0], [0, -1], [0, 1]]

        # parsing map layout and environment probabilities
        self._parse_layout(layout_file)
        self._parse_prob(prob_file)

        # precompute transition matrices to speed up value iteration
        self._precompute_pirate_transitions()
        self._precompute_ship_transitions()

        # dictionaries to store the solved value functions and optimal policy tables
        self.P_tables = {}
        self.V_tables = {}

    def _parse_layout(self, layout_file):
        # reading the grid layout line by line to extract the exact input 
        with open(layout_file, "r") as f:
            rows = [line.strip() for line in f.readlines() if line.strip()]

        self.N = len(rows)
        self.land = set()
        self.treasures = []
        self.fort = None
        self.pirate_area = []
        p1_init = None
        p2_init = None
        self.ship_init = None

        for i, row in enumerate(rows):
            for j, c in enumerate(row):
                loc = (i, j)
                if c == 'L':
                    self.land.add(loc)
                elif c == 'T':
                    self.treasures.append(loc)
                elif c == 'F':
                    self.fort = loc
                elif c == '1':
                    p1_init = loc
                    self.pirate_area.append(loc)
                elif c == '2':
                    p2_init = loc
                    self.pirate_area.append(loc)
                elif c == '!':
                    self.pirate_area.append(loc)
                elif c == 'S':
                    self.ship_init = loc

        #separating the pirate cells into two distinct connected areas
        self.pirate_areas = self._get_pirate_areas(self.pirate_area, p1_init, p2_init)
        
        # finding all valid ship cells meaning water and map them to indices
        self.valid_ship_cells = [
            (i, j) for i in range(self.N) for j in range(self.N) if (i, j) not in self.land
        ]
        self.ship_cell_to_idx = {loc: idx for idx, loc in enumerate(self.valid_ship_cells)}
        self.num_ship_cells = len(self.valid_ship_cells)

        # index mapping for pirate locations
        self.p1_cell_to_idx = {loc: idx for idx, loc in enumerate(self.pirate_areas[0])}
        self.p2_cell_to_idx = {loc: idx for idx, loc in enumerate(self.pirate_areas[1])}
        self.K1 = len(self.pirate_areas[0])
        self.K2 = len(self.pirate_areas[1])

    def _get_pirate_areas(self, locations, p1_init, p2_init):
        # using DFS to find area which is connected component in graph for pirate 1
        visited = {loc: False for loc in locations}
        stack = [locations[0]]
        visited[locations[0]] = True
        p1_area = self._dfs(stack, visited)
        
        #remaining unvisited cells belong to Pirate 2 area
        stack = []
        for loc in visited:
            if not visited[loc]:
                visited[loc] = True
                stack = [loc]
                break
        p2_area = self._dfs(stack, visited)

        # matching each area to the correct pirate starting location
        if p1_init in p2_area or (p2_init in p1_area):
            p1_area, p2_area = p2_area, p1_area

        return [p1_area, p2_area]

    def _dfs(self, stack, visited):
        area = []
        while len(stack) > 0:
            loc = stack.pop(-1)
            area.append(loc)
            for d in self._action_delta:
                nloc = (loc[0] + d[0], loc[1] + d[1])
                if nloc in visited and not visited[nloc]:
                    visited[nloc] = True
                    stack.append(nloc)
        return area

    def _parse_prob(self, prob_file):
        # reading transition probabilities and reward parameters
        with open(prob_file, "r") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

        self.ps =float(lines[0])
        self.p1_prob =[float(x) for x in lines[1].split()]
        self.p2_prob =[float(x) for x in lines[2].split()]
        rewards_list =[float(x) for x in lines[3].split()]
        self.rewards = {
            'step':  rewards_list[0],
            'treasure':rewards_list[1],
            'fort': rewards_list[2],
            'pirate':rewards_list[3]
        }
        self.gamma = float(lines[4])

    def _move(self, loc, action):
        #to compute target coordinate given an action and initial location
        d = self._action_delta[action]
        return (loc[0] + d[0], loc[1] + d[1])

    def _precompute_pirate_transitions(self):
        # building 1-step Markov transition matrix M1 for Pirate 1
        self.M1 = np.zeros((self.K1, self.K1), dtype=np.float64)
        area1_set = set(self.pirate_areas[0])
        for i, loc in enumerate(self.pirate_areas[0]):
            for a, p in enumerate(self.p1_prob):
                if p <= 0:
                    continue
                nloc = self._move(loc, a)
                #  if pirate tries to move out of its area it bounces back and stays at the same location
                if nloc not in area1_set:
                    nloc = loc
                j = self.p1_cell_to_idx[nloc]
                self.M1[i, j] += p

        # building 1-step Markov transition matrix M2 for Pirate 2
        self.M2 = np.zeros((self.K2, self.K2), dtype=np.float64)
        area2_set = set(self.pirate_areas[1])
        for i, loc in enumerate(self.pirate_areas[1]):
            for a, p in enumerate(self.p2_prob):
                if p <= 0:
                    continue
                nloc = self._move(loc, a)
                if nloc not in area2_set:
                    nloc = loc
                j = self.p2_cell_to_idx[nloc]
                self.M2[i, j] += p

    def _precompute_ship_transitions(self):
        # precomputing next cell for ship transitions and boundary/land collision bounce
        self.ship_next_idx = np.zeros((self.num_ship_cells, 4), dtype=np.int32)
        for s_idx, loc in enumerate(self.valid_ship_cells):
            for a_exec in range(4):
                nloc = self._move(loc, a_exec)
                if nloc[0] < 0 or nloc[0] >= self.N or nloc[1] < 0 or nloc[1] >= self.N or (nloc in self.land):
                    nloc = loc
                self.ship_next_idx[s_idx, a_exec] = self.ship_cell_to_idx[nloc]

        # wind slip probabilities: intended action has prob ps, other 3 have (1-ps)/3
        slip_prob = (1.0 - self.ps) / 3.0
        self.ship_exec_probs = np.full((4, 4), slip_prob, dtype=np.float64)
        for a in range(4):
            self.ship_exec_probs[a, a] = self.ps

    def learn_policy(self, time_limit):
        """
        Solving MDP using stage-wise Bellman Value Iteration.
        We solve the sub-MDPs in reverse topological order of remaining treasures :
        Stage 0 (0 treasures) ->  Stage 1 (1 treasure) -> Stage 2 (both treasures)
        """
        start_time = time.time()

        self.V_tables = {mask: np.zeros((self.num_ship_cells, self.K1, self.K2), dtype=np.float64) for mask in range(4)}
        self.P_tables = {mask: np.zeros((self.num_ship_cells, self.K1, self.K2), dtype=np.int8) for mask in range(4)}

        # stage order: mask 0 (empty), mask 1 (T0 only), mask 2 (T1 only), mask 3 (both)
        stage_order = [0, 1, 2, 3]
        theta = 1e-5
        gamma = self.gamma
        rs = self.rewards['step']
        rf = self.rewards['fort']
        rp = self.rewards['pirate']
        rt = self.rewards['treasure']

        t0_loc = self.treasures[0] if len(self.treasures) > 0 else None
        t1_loc = self.treasures[1] if len(self.treasures) > 1 else None

        area1_set = set(self.pirate_areas[0])
        area2_set = set(self.pirate_areas[1])

        # precomputing boolean mask for non-terminal states and collision probabilities
        non_terminal_mask = np.ones((self.num_ship_cells, self.K1, self.K2), dtype=bool)
        P_col = np.zeros((self.num_ship_cells, self.K1, self.K2), dtype=np.float64)
        is_fort = np.zeros(self.num_ship_cells, dtype=bool)
        is_t0 = np.zeros(self.num_ship_cells, dtype=bool)
        is_t1 = np.zeros(self.num_ship_cells, dtype=bool)

        for s_idx, loc in enumerate(self.valid_ship_cells):
            #Fort is a terminal state
            if loc == self.fort:
                non_terminal_mask[s_idx, :, :] = False
                is_fort[s_idx] = True
            # pirate collision is also a terminal state
            if loc in area1_set:
                k1 = self.p1_cell_to_idx[loc]
                non_terminal_mask[s_idx, k1, :] = False
                P_col[s_idx] += self.M1[:, k1:k1+1]
            if loc in area2_set:
                k2 = self.p2_cell_to_idx[loc]
                non_terminal_mask[s_idx, :, k2] = False
                P_col[s_idx] += self.M2[:, k2:k2+1].T

            if t0_loc is not None and loc == t0_loc:
                is_t0[s_idx] = True
            if t1_loc is not None and loc == t1_loc:
                is_t1[s_idx] = True

        P_no_col = 1.0 - P_col
        R_col = P_col * (rs + rp)

        lower_stage_EV = {}
        total_budget = max(0.05, float(time_limit) * 0.95)

        # solve each treasure stage one by one
        for idx, mask in enumerate(stage_order):
            V_curr = self.V_tables[mask]

            # building immediate rewards and transition targets for the current mask
            R_no_col = np.zeros((self.num_ship_cells, self.K1, self.K2), dtype=np.float64)
            has_future = np.ones(self.num_ship_cells, dtype=bool)
            future_mask_idx = np.full(self.num_ship_cells, mask, dtype=np.int32)

            for s_idx in range(self.num_ship_cells):
                if is_fort[s_idx]:
                    R_no_col[s_idx] = P_no_col[s_idx] * (rs + rf)
                    has_future[s_idx] = False
                elif (mask & 1) and is_t0[s_idx]:
                    R_no_col[s_idx] = P_no_col[s_idx] * (rs + rt)
                    future_mask_idx[s_idx] = mask ^ 1
                elif (mask & 2) and is_t1[s_idx]:
                    R_no_col[s_idx] = P_no_col[s_idx] * (rs + rt)
                    future_mask_idx[s_idx] = mask ^ 2
                else:
                    R_no_col[s_idx] = P_no_col[s_idx] * rs

            R_imm = R_col + R_no_col

            #time deadline for this stage
            stage_deadline = start_time + (idx + 1) * (total_budget / len(stage_order))

            iter_count = 0
            # Value Iteration loop for the current stage
            while True:
                iter_count += 1
                if time.time() > stage_deadline and iter_count > 1:
                    break

                # Compute expected future value over independent pirate movements
                EV_curr = np.einsum('ia,sab,jb->sij', self.M1, V_curr, self.M2)

                # Assemble target value after arriving at next cell
                Target_V = R_imm.copy()
                for s_idx in range(self.num_ship_cells):
                    if not has_future[s_idx]:
                        continue
                    m_dest = future_mask_idx[s_idx]
                    if m_dest == mask:
                        Target_V[s_idx] += gamma * EV_curr[s_idx]
                    else:
                        Target_V[s_idx] += gamma * lower_stage_EV[m_dest][s_idx]

                # computing Q-values across all 4 actions with wind uncertainty
                V_exec = Target_V[self.ship_next_idx.T]
                # using einsum for extreme efficiency
                Q_all = np.einsum('ae,esij->asij', self.ship_exec_probs, V_exec)

                # Bellman optimality backup:
                # V(s) = max_a Q(s, a)
                V_new = np.max(Q_all, axis=0)
                V_new[~non_terminal_mask] = 0.0

                # checking max value change on non-terminal states
                delta = np.max(np.abs(V_new[non_terminal_mask] - V_curr[non_terminal_mask]))
                V_curr[:] = V_new

                if delta < theta or gamma == 0.0:
                    break

            # extracting optimal policy for this stage
            self.P_tables[mask] = np.argmax(Q_all, axis=0).astype(np.int8)
            lower_stage_EV[mask] = np.einsum('ia,sab,jb->sij', self.M1, V_curr, self.M2)

    def _get_treasure_mask(self, treasure_locations):
        #converting list of remaining treasures to a 2-bit mask
        mask = 0
        if len(self.treasures) > 0 and self.treasures[0] in treasure_locations:
            mask |= 1
        if len(self.treasures) > 1 and self.treasures[1] in treasure_locations:
            mask |= 2
        return mask

    def get_action(self, ship_location, pirate_locations, treasure_locations) -> int:
        """
        Returning the optimal action for the current state using O(1) table lookup.
        """
        s_idx = self.ship_cell_to_idx.get(ship_location, 0)
        p1_idx = self.p1_cell_to_idx.get(pirate_locations[0], 0)
        p2_idx = self.p2_cell_to_idx.get(pirate_locations[1], 0)
        mask = self._get_treasure_mask(treasure_locations)

        return int(self.P_tables[mask][s_idx, p1_idx, p2_idx])