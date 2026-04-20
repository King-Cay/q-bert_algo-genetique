import math
import random

# --- Géométrie (pour compatibilité distances / éventuel rendu) ---
START_X, START_Y = 460, 30
MOVE_X, MOVE_Y = 50, 80

N_ROWS = 7                 # 7 rangées -> 28 tuiles
N_TILES = N_ROWS * (N_ROWS + 1) // 2  # 28


def is_valid_rc(r: int, c: int) -> bool:
    return 0 <= r < N_ROWS and 0 <= c <= r


def rc_to_xy(r: int, c: int) -> tuple[int, int]:
    """Centre logique de la tuile en pixels."""
    x = START_X + (2 * c - r) * MOVE_X
    y = START_Y + r * MOVE_Y
    return x, y


def step_rc(r: int, c: int, action: int) -> tuple[int, int]:
    """
    Convention actions:
      0: up-left
      1: up-right
      2: down-left
      3: down-right
    """
    if action == 0:
        return r - 1, c - 1
    if action == 1:
        return r - 1, c
    if action == 2:
        return r + 1, c
    if action == 3:
        return r + 1, c + 1
    raise ValueError("action invalide (doit être 0..3)")


class QbertEnv:
    def __init__(self):
        self.reset()

    # -------------------------
    # RESET
    # -------------------------
    def reset(self):
        # Joueur (discret)
        self.player_r = 0
        self.player_c = 0

        # Tiles (matrice triangulaire)
        self.tile_counter = [[0] * (r + 1) for r in range(N_ROWS)]  # visites par tuile

        # Levels
        self.level = 1
        self.required_passes = 1

        # Game state
        self.score = 0
        self.steps = 0
        self.max_steps = 400
        self.game_over = False

        # Anti-camping
        self.last_new_tile_step = 0
        self.previous_action = None

        # Ennemi (discret). On le fait spawn rangée 1 aléatoire (0 ou 1)
        self.enemy_r = 1
        self.enemy_c = 0 if random.random() < 0.5 else 1
        self.enemy_timer = 0

        return self.get_state()

    # -------------------------
    # UTILITAIRES
    # -------------------------
    def player_xy(self):
        return rc_to_xy(self.player_r, self.player_c)

    def enemy_xy(self):
        return rc_to_xy(self.enemy_r, self.enemy_c)

    # -------------------------
    # LOGIQUE DU JEU
    # -------------------------
    def move_player(self, action: int) -> bool:
        nr, nc = step_rc(self.player_r, self.player_c, action)
        if not is_valid_rc(nr, nc):
            return False
        self.player_r, self.player_c = nr, nc
        return True

    def update_enemy(self):
        """
        Ennemi simple: descend de 1 rangée toutes les 2 steps,
        et choisit (down-left) ou (down-right) de façon random.
        """
        self.enemy_timer += 1
        if self.enemy_timer % 2 != 0:
            return

        er, ec = self.enemy_r, self.enemy_c
        # descend
        er2 = er + 1
        # choisit gauche/droite
        if random.random() > 0.5:
            ec2 = ec + 1
        else:
            ec2 = ec

        # Si invalide ou sorti, respawn
        if not is_valid_rc(er2, ec2):
            self.enemy_r = 1
            self.enemy_c = 0 if random.random() < 0.5 else 1
            return

        self.enemy_r, self.enemy_c = er2, ec2

    def check_enemy_collision(self) -> bool:
        # collision "même tuile" 
        if (self.enemy_r == self.player_r) and (self.enemy_c == self.player_c):
            return True

        ex, ey = self.enemy_xy()
        px, py = self.player_xy()
        dist = math.sqrt((ex - px) ** 2 + (ey - py) ** 2)
        return dist < 60

    # -------------------------
    # LOGIQUE RL : REWARD + STATE
    # -------------------------
    def compute_tile_reward(self) -> float:
        r, c = self.player_r, self.player_c
        current_passes = self.tile_counter[r][c]

        # Nouvelle progression
        if current_passes < self.required_passes:
            self.tile_counter[r][c] = current_passes + 1
            self.last_new_tile_step = self.steps
            return +5.0

        # Tuile déjà validée
        return -0.2

    def compute_jitter_penalty(self, action: int) -> float:
        if self.previous_action is None:
            return 0.0

        opposite = (
            (action == 0 and self.previous_action == 3) or
            (action == 3 and self.previous_action == 0) or
            (action == 1 and self.previous_action == 2) or
            (action == 2 and self.previous_action == 1)
        )
        return -0.5 if opposite else 0.0

    def compute_camping_penalty(self) -> float:
        # Même logique qu'avant: si trop longtemps sans nouvelle tuile => game over
        if (self.steps - self.last_new_tile_step) > 20:
            self.game_over = True
            return -2.0
        return 0.0

    def check_level_completion(self) -> float:
        for r in range(N_ROWS):
            for c in range(r + 1):
                if self.tile_counter[r][c] < self.required_passes:
                    return 0.0

        # Bonus de niveau
        bonus = 10.0

        # Passage au niveau suivant
        if self.level == 1:
            self.level = 2
            self.required_passes = 2
            self.tile_counter = [[0] * (r + 1) for r in range(N_ROWS)]
            self.last_new_tile_step = self.steps
            return bonus  # on continue le jeu

        # Niveau 2 terminé => fin du jeu
        self.game_over = True
        return bonus

    def compute_reward(self, action: int) -> float:
        reward = 0.0

        # Jitter
        reward += self.compute_jitter_penalty(action)
        self.previous_action = action

        # Tuile
        reward += self.compute_tile_reward()

        # Camping
        reward += self.compute_camping_penalty()

        # Progression de niveau
        reward += self.check_level_completion()

        return reward

    def get_state(self):
        """
        State (10 features comme ta version d'env originale):
          0: player_x_norm
          1: player_y_norm
          2: dx_enemy_norm
          3: dy_enemy_norm
          4: progress_norm
          5: level (1 ou 2)
          6-9: 4 voisins (valeurs -1/-0.8/-0.5/+1)
        """
        px, py = self.player_xy()
        ex, ey = self.enemy_xy()

        dx_enemy = (ex - px) / 1024.0
        dy_enemy = (ey - py) / 768.0

        state = [
            px / 1024.0,
            py / 768.0,
            dx_enemy,
            dy_enemy
        ]

        # progression (0..1)
        progress = 0
        for r in range(N_ROWS):
            for c in range(r + 1):
                progress += min(self.tile_counter[r][c], self.required_passes)
        state.append(progress / (N_TILES * self.required_passes))

        # level
        state.append(self.level)

        # voisins (dans le même ordre qu'avant)
        neighbors = [
            step_rc(self.player_r, self.player_c, 0),
            step_rc(self.player_r, self.player_c, 1),
            step_rc(self.player_r, self.player_c, 2),
            step_rc(self.player_r, self.player_c, 3),
        ]

        for nr, nc in neighbors:
            # case invalide
            if not is_valid_rc(nr, nc):
                state.append(-1.0)
                continue

            # ennemi proche (distance pixel)
            nx, ny = rc_to_xy(nr, nc)
            dist_enemy = math.sqrt((ex - nx) ** 2 + (ey - ny) ** 2)
            if dist_enemy < 60:
                state.append(-0.8)
                continue

            visits = self.tile_counter[nr][nc]
            if visits >= self.required_passes:
                state.append(-0.5)  # tuile déjà validée
            else:
                state.append(1.0)   # tuile utile

        return state

    # -------------------------
    # STEP PRINCIPAL
    # -------------------------
    def step(self, action: int):
        self.steps += 1

        # Déplacement
        ok = self.move_player(action)

        # Mort par "chute" = move invalide
        if not ok:
            self.game_over = True
            return -1000, True

        # Ennemi
        self.update_enemy()
        if self.check_enemy_collision():
            self.game_over = True
            return -500, True

        # Reward RL
        reward = self.compute_reward(action)

        # Fin par limite de steps
        if self.steps >= self.max_steps:
            self.game_over = True

        return reward, self.game_over
