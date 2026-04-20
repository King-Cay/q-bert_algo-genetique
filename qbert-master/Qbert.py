import torch
import torch.nn as nn
import numpy as np
import pygame, sys
from pygame.locals import *
from random import randint
import math
import time

# --- INITIALISATION ---
pygame.init()

AUDIO_ENABLED = True
try:
    pygame.mixer.init()
except pygame.error:
    print("Attention: Aucun périphérique audio trouvé. Le jeu continuera sans son.")
    AUDIO_ENABLED = False

winScreen = pygame.display.set_mode((1024, 768), 0, 32)

class DummySound:
    def play(self): pass

def load_sound(path):
    if AUDIO_ENABLED:
        try:
            return pygame.mixer.Sound(path)
        except:
            return DummySound()
    else:
        return DummySound()

pygame.display.set_caption('Q*bert')

winScreen = pygame.display.set_mode((1024, 768), 0, 32)
pygame.display.set_caption('Q*bert Arcade - Animated Edition')

# --- COULEURS ---
clrBlack = pygame.Color(0, 0, 0)
clrWhite = pygame.Color(240, 240, 240)
clrRed = pygame.Color(255, 50, 50)
clrYellow = pygame.Color(255, 230, 0)
clrIntermediate = pygame.Color(0, 100, 255)

# Couleurs Pyramide (ECLAIRCIES pour mieux ressortir sur le fond étoilé)
clrCubeTop = pygame.Color(0, 220, 220)    # Cyan vif
clrCubeLeft = pygame.Color(220, 220, 220) # Gris très clair
clrCubeRight = pygame.Color(50, 50, 200)  # Bleu plus clair (au lieu de 0,0,160)
clrOutline = pygame.Color(0, 0, 0)        # Contour totalement noir

# --- IMAGES ---
imgPlayerDownLeft = 'images/playerleftdown.png'
imgPlayerDownRight = 'images/playerdownright.png'
imgPlayerDownRightLives = 'images/playerlittle.png'
imgPlayerUpLeft = 'images/playerupleft.png'
imgPlayerUpRight = 'images/playerupright.png'
imgPlayerDownLeftJump = 'images/playerleftdownjump.png'
imgPlayerDownRightJump = 'images/playerdownrightjump.png'
imgPlayerUpLeftJump = 'images/playerupleftJump.png'
imgPlayerUpRightJump = 'images/playeruprightjump.png'
imgPlayer = 'images/playerleftdown.png'
imgRedBall = 'images/redEnemyBall.png'
imgGreenBall = 'images/greenEnemyBall.png'
imgNothingBall = 'images/nothingEnemyBall.png'
imgPlayerSwear = 'images/swearqbert.png'
imgPlayerSpindownleft = 'images/downleftspin.png'
imgPlayerSpindownright = 'images/downrightspin.png'
imgDisk = 'images/disk.png'
imgPurpleBall= 'images/purpleEnemyBall.png'
#imgPurpleBall= 'RedEnemyBall.png'
imgSnake='images/snake.png'
imgLose=pygame.image.load('images/qbertloses.png')
imgStart=pygame.image.load('images/startscreenqbert.jpg')
imgWin=pygame.image.load('images/qbertloses.png')

Livesigns = pygame.image.load(imgPlayerDownRightLives).convert_alpha()
PlayerSpin = pygame.image.load(imgDisk)
PlayerSwear = pygame.image.load(imgPlayerSwear).convert_alpha()

# --- SONS ---
pygame.mixer.pre_init(44100, -16, 2, 2048)
sndQBJump = load_sound('music/jump1.wav')
sndQBDeath1 = load_sound('music/jump1.wav')
sndQBDeath2 = load_sound('music/jump1.wav')
sndQBWin = load_sound('music/jump1.wav')
sndEnemyJump = load_sound('music/jump2.wav')
sndQBStart = load_sound('music/gamestart.wav')

# --- VARIABLES GLOBALES ---
lives = 3
term = 0  
totalScore = 0
myfont = pygame.font.SysFont("Britannic Bold", 40)


# --- IA ---
def create_model(n_inputs=10, n_hidden=64, n_outputs=4):
    model = nn.Sequential(
        nn.Linear(n_inputs, n_hidden),
        nn.ReLU(),
        nn.Linear(n_hidden, n_hidden),
        nn.ReLU(),
        nn.Linear(n_hidden, n_outputs)
    )
    return model

def vector_to_model(model, vector):
    offset = 0
    for param in model.parameters():
        param_numel = param.numel()
        param_data = vector[offset:offset+param_numel]
        param.data = torch.tensor(param_data).view(param.shape).float()
        offset += param_numel


# Charger le cerveau
try:
    best_weights = np.load("qbert_best_weights.npy")
    brain = create_model()
    vector_to_model(brain, best_weights)
    brain.eval()
    print("Cerveau IA chargé avec succès !")
    AI_MODE = True
except FileNotFoundError:
    print("Pas de fichier de poids trouvé, passage en mode manuel.")
    AI_MODE = False


_X0, _Y0 = 460, 30     
_DX, _DY = 50, 80
N_ROWS = 7
N_TILES = 28

# Actions: 0=UpLeft, 1=UpRight, 2=DownLeft, 3=DownRight
_ACTION_TO_DRC = {
    0: (-1, -1),
    1: (-1,  0),
    2: ( 1,  0),
    3: ( 1,  1),
}

def rc_to_xy(r, c):
    x = _X0 + (-r + 2*c) * _DX
    y = _Y0 + r * _DY
    return int(x), int(y)

def xy_to_rc(px, py):
    dy = py - _Y0
    if dy % _DY != 0:
        return None
    r = dy // _DY
    if r < 0 or r >= N_ROWS:
        return None

    dx = px - _X0
    if dx % _DX != 0:
        return None
    k = dx // _DX  # k = -r + 2c
    num = k + r
    if num % 2 != 0:
        return None
    c = num // 2
    if c < 0 or c > r:
        return None

    x2, y2 = rc_to_xy(r, c)
    if x2 != px or y2 != py:
        return None
    return int(r), int(c)

def is_valid_rc(r, c):
    return (0 <= r < N_ROWS) and (0 <= c <= r)

def step_rc(r, c, action):
    dr, dc = _ACTION_TO_DRC[action]
    return r + dr, c + dc


def get_game_state(px, py, enemies, progress_norm_unused, round_amt, tile_states,
                   snake_obj=None, snake_active=False):
    """
    Output (10 features):
      0: player_x_norme
      1: player_y_norme
      2: dx_enemy_norme
      3: dy_enemy_norme
      4: progress_norme (0..1) 
      5: round
      6-9: 4 cases voisines associées à une valeur selon leur état
    """

    player_x_norm = px / 1024.0
    player_y_norm = py / 768.0

    # --- Dangers de l'environnement ---
    dangers_xy = [(b.x, b.y) for b in enemies]
    if snake_active and snake_obj is not None:
        dangers_xy.append((snake_obj.x, snake_obj.y))

    # --- Danger le plus proche ---
    if not dangers_xy:
        ex, ey = px, py
    else:
        ex, ey = min(dangers_xy, key=lambda t: (t[0] - px) ** 2 + (t[1] - py) ** 2)

    dx_enemy = (ex - px) / 1024.0
    dy_enemy = (ey - py) / 768.0

    state = [player_x_norm, player_y_norm, dx_enemy, dy_enemy]

    required_passes = int(round_amt)  
    progress = 0.0

    for r in range(N_ROWS):
        for c in range(r + 1):
            tx, ty = rc_to_xy(r, c)
            v = tile_states.get((tx, ty), 0)

            if required_passes == 1:
                visits = 1 if v >= 2 else 0
            else:
                if v <= 0:
                    visits = 0
                elif v == 1:
                    visits = 1
                else:
                    visits = 2

            progress += min(visits, required_passes)

    progress_norm = progress / (N_TILES * required_passes)
    state.append(progress_norm)

    state.append(int(round_amt))  

    prc = xy_to_rc(px, py)
    if prc is None:
        state.extend([-1.0, -1.0, -1.0, -1.0])
        return state

    pr, pc = prc
    neighbors = [
        step_rc(pr, pc, 0),
        step_rc(pr, pc, 1),
        step_rc(pr, pc, 2),
        step_rc(pr, pc, 3),
    ]

    for nr, nc in neighbors:
        if not is_valid_rc(nr, nc):
            state.append(-1.0)
            continue

        nx, ny = rc_to_xy(nr, nc)

        dist_enemy = math.hypot(ex - nx, ey - ny)
        if dist_enemy < 60:
            state.append(-0.8)
            continue

        # visits at neighbor (mapped from tile_states)
        v = tile_states.get((nx, ny), 0)
        if required_passes == 1:
            visits = 1 if v >= 2 else 0
        else:
            if v <= 0:
                visits = 0
            elif v == 1:
                visits = 1
            else:
                visits = 2

        if visits >= required_passes:
            state.append(-0.5)  # already validated
        else:
            state.append(1.0)   # useful

    return state


# --- FONCTIONS GRAPHIQUES ---

stars = []
def init_stars(num_stars=150):
    stars.clear()
    for _ in range(num_stars):
        stars.append([randint(0, 1024), randint(0, 768), randint(1, 3), randint(1, 2)])

def draw_background():
    winScreen.fill(clrBlack)
    for star in stars:
        pygame.draw.circle(winScreen, (150, 150, 200), (star[0], star[1]), star[3])
        star[1] += star[2]
        if star[1] > 768:
            star[1] = 0
            star[0] = randint(0, 1024)

def draw_cube_face(surface, color, points):
    pygame.draw.polygon(surface, color, points)
    pygame.draw.polygon(surface, clrOutline, points, 3)

def draw_text_shadow(text, font, color, x, y):
    s = font.render(text, 1, (0,0,0))
    t = font.render(text, 1, color)
    winScreen.blit(s, (x+2, y+2))
    winScreen.blit(t, (x, y))

# --- FONCTION DESSIN PYRAMIDE CORRIGÉE ---
def draw_pyramid(tile_states):

    pygame.draw.polygon(winScreen, clrBlack, ((500, 30), (100, 700), (900, 700)))

    for x in range (0,7):
        draw_cube_face(winScreen, clrCubeRight, ((500-50*x,50+80*x), (450-50*x,80+80*x), (500-50*x,110+80*x),(550-50*x,80+80*x)))
        draw_cube_face(winScreen, clrCubeLeft, ((450-50*x,80+80*x), (500-50*x,110+80*x), (500-50*x,160+80*x),(450-50*x,130+80*x)))
        draw_cube_face(winScreen, clrCubeTop, ((500-50*x,110+80*x), (550-50*x,80+80*x), (550-50*x,130+80*x),(500-50*x,160+80*x)))
        
        draw_cube_face(winScreen, clrCubeRight, ((500+50*x,50+80*x), (450+50*x,80+80*x), (500+50*x,110+80*x),(550+50*x,80+80*x)))
        draw_cube_face(winScreen, clrCubeLeft, ((450+50*x,80+80*x), (500+50*x,110+80*x), (500+50*x,160+80*x),(450+50*x,130+80*x)))
        draw_cube_face(winScreen, clrCubeTop, ((500+50*x,110+80*x), (550+50*x,80+80*x), (550+50*x,130+80*x),(500+50*x,160+80*x)))

 
    for x in range (0,5):
        draw_cube_face(winScreen, clrCubeRight, ((500-50*x,210+80*x), (450-50*x,240+80*x), (500-50*x,270+80*x),(550-50*x,240+80*x)))
        draw_cube_face(winScreen, clrCubeLeft, ((450-50*x,240+80*x), (500-50*x,270+80*x), (500-50*x,320+80*x),(450-50*x,290+80*x)))
        draw_cube_face(winScreen, clrCubeTop, ((500-50*x,270+80*x), (550-50*x,240+80*x), (550-50*x,290+80*x),(500-50*x,320+80*x)))
        
        draw_cube_face(winScreen, clrCubeRight, ((500+50*x,210+80*x), (450+50*x,240+80*x), (500+50*x,270+80*x),(550+50*x,240+80*x)))
        draw_cube_face(winScreen, clrCubeLeft, ((450+50*x,240+80*x), (500+50*x,270+80*x), (500+50*x,320+80*x),(450+50*x,290+80*x)))
        draw_cube_face(winScreen, clrCubeTop, ((500+50*x,270+80*x), (550+50*x,240+80*x), (500+50*x,290+80*x),(500+50*x,320+80*x)))

    for x in range (0,3):
        draw_cube_face(winScreen, clrCubeRight, ((500-50*x,370+80*x), (450-50*x,400+80*x), (500-50*x,430+80*x),(550-50*x,400+80*x)))
        draw_cube_face(winScreen, clrCubeLeft, ((450-50*x,400+80*x), (500-50*x,430+80*x), (500-50*x,480+80*x),(450-50*x,450+80*x)))
        draw_cube_face(winScreen, clrCubeTop, ((500-50*x,430+80*x), (550-50*x,400+80*x), (550-50*x,450+80*x),(500-50*x,480+80*x)))
        
        draw_cube_face(winScreen, clrCubeRight, ((500+50*x,370+80*x), (450+50*x,400+80*x), (500+50*x,430+80*x),(550+50*x,400+80*x)))
        draw_cube_face(winScreen, clrCubeLeft, ((450+50*x,400+80*x), (500+50*x,430+80*x), (500+50*x,480+80*x),(450+50*x,450+80*x)))
        draw_cube_face(winScreen, clrCubeTop, ((500+50*x,430+80*x), (550+50*x,400+80*x), (500+50*x,450+80*x),(500+50*x,480+80*x)))

 
    draw_cube_face(winScreen, clrCubeRight, ((500,530), (450,560), (500,590),(550,560)))
    draw_cube_face(winScreen, clrCubeLeft, ((450,560), (500,590), (500,640),(450,610)))
    draw_cube_face(winScreen, clrCubeTop, ((500,590), (550,560), (550,610),(500,640)))

    for (px, py), state in tile_states.items():
        if state == 1:
            draw_cube_face(winScreen, clrIntermediate, ((px+40,py+20),(px-10,py+50),(px+40,py+80),(px+90,py+50)))
        elif state == 2:
            draw_cube_face(winScreen, clrYellow, ((px+40,py+20),(px-10,py+50),(px+40,py+80),(px+90,py+50)))
            
def draw_hud(score, round_num, lives):
    hud_surf = pygame.Surface((250, 300))
    hud_surf.set_alpha(100)
    hud_surf.fill((50,50,50))
    winScreen.blit(hud_surf, (50, 80))

    draw_text_shadow("Score:", myfont, clrRed, 80, 100)
    draw_text_shadow(str(score), myfont, clrWhite, 80, 130)
    draw_text_shadow("Lives:", myfont, clrRed, 80, 180)
    for i in range(lives):
        winScreen.blit(Livesigns, (80 + i*30, 210))
    draw_text_shadow("Round:", myfont, clrRed, 80, 260)
    draw_text_shadow(str(round_num), myfont, clrWhite, 80, 290)

# --- ANIMATION DE SAUT ---
def animate_jump(start_pos, end_pos, player_img, visited_list, enemies_list, snake_obj, snake_active, score_curr, round_curr, lives_curr):
    """Effectue un saut parabolique bloquant"""
    sx, sy = start_pos
    ex, ey = end_pos
    frames = 8 # Vitesse du saut
    
    sndQBJump.play()

    for i in range(frames + 1):
        pygame.event.pump()
        t = i / float(frames)
        
        cur_x = sx + (ex - sx) * t
        
        linear_y = sy + (ey - sy) * t
        height = 40 
        arc = height * math.sin(t * math.pi)
        cur_y = linear_y - arc

        # Rendu
        draw_background()
        draw_pyramid(visited_list)
        draw_hud(score_curr, round_curr, lives_curr)
        
        # Disques
        if not diskUsedleft: winScreen.blit(PlayerSpin, (160, 390))
        if not diskUsedright: winScreen.blit(PlayerSpin, (780, 390))

        # Ennemis
        for b in enemies_list:
            winScreen.blit(b.image, (b.x, b.y))
        if snake_active and snake_obj: 
            # On utilise les offsets dynamiques de l'objet snake (boule ou serpent)
            winScreen.blit(snake_obj.image, (snake_obj.x + snake_obj.offset_x, snake_obj.y + snake_obj.offset_y))

        # Joueur (Conversion en int pour éviter les erreurs)
        winScreen.blit(player_img, (int(cur_x), int(cur_y)))
        
        pygame.display.update()
        pygame.time.delay(15) 
    
    pygame.event.clear()

# --- CLASSES ---
class ball:
    def __init__(self):
        self.color = randint(0,1)
        self.position = randint(0,1)
        if self.position == 0: self.x, self.y = 410, 110
        else: self.x, self.y = 510, 110
        if self.color == 0: self.image = pygame.image.load(imgRedBall).convert_alpha()
        else: self.image = pygame.image.load(imgGreenBall).convert_alpha()
        self.pattern = randint(0,3)
        winScreen.blit(self.image, (self.x,self.y))		
    
    def collision(self):
        return math.sqrt((self.x - PlayerX)**2 + (self.y-PlayerY)**2)<60

    def update(self, speed):
        global loop, term, sndEnemyJump 
        
        if self.y < 520:
            if self.pattern == 0:
                if (loop+5) % speed == 0: self.x-=50; self.y+=80; sndEnemyJump.play() # Utilisation de speed
            elif self.pattern == 1:
                if (loop+5) % speed == 0: self.x+=50; self.y+=80; sndEnemyJump.play() # Utilisation de speed
            else: # Randoms
                if (loop+5) % speed == 0: # Utilisation de speed
                    self.y+=80; sndEnemyJump.play()
                    term+=1
                    if self.pattern==2: self.x += 50 if term%2==0 else -50
                    else: self.x -= 50 if term%2==0 else 50
        else:
            self.image = pygame.image.load(imgNothingBall).convert_alpha()
        winScreen.blit(self.image, (self.x,self.y))

class purple:
    def __init__(self):
        self.snakeimg = False
        self.x, self.y = 460, 190
        
        # --- PHASE BOULE (Identique à la boule verte) ---
        self.image = pygame.image.load(imgPurpleBall).convert_alpha()
        
        # Pas de décalage pour la boule, elle est posée comme les autres
        self.offset_x = 0
        self.offset_y = 0
        
        winScreen.blit(self.image, (self.x, self.y))
        
    def update(self, speed):
        global loop, PlayerX, PlayerY
        
        if self.x >= 660: self.snakeimg = True 
        
        current_raw_img = None
        
        if self.snakeimg:
            # --- PHASE SERPENT ---
            if (loop+5)%speed==0:
                if self.y > 510: 
                    current_raw_img = pygame.image.load(imgNothingBall).convert_alpha()
                else:
                    current_raw_img = pygame.image.load(imgSnake).convert_alpha()
                    # IA simple
                    if self.x <= PlayerX and self.y >= PlayerY: self.x+=50; self.y-=80
                    elif self.x <= PlayerX and self.y <= PlayerY: self.x+=50; self.y+=80
                    elif self.x > PlayerX and self.y < PlayerY: self.x-=50; self.y+=80
                    elif self.x > PlayerX and self.y > PlayerY: self.x-=50; self.y-=80
                    sndEnemyJump.play()
            
            # Si c'est le serpent, on le garde grand et imposant
            if current_raw_img:
                self.image = pygame.transform.scale(current_raw_img, (50, 80)) 
                # On ajuste le serpent pour qu'il ne flotte pas (offsets négatifs)
                self.offset_x = -5
                self.offset_y = -30
                
        else:
            # --- PHASE BOULE (Retour à la normale) ---
            ball_speed = max(3, int(speed / 2))
            if (loop+5)%ball_speed==0: 
                self.x+=50; self.y+=80; sndEnemyJump.play()
            
            if not self.snakeimg:
                 current_raw_img = pygame.image.load(imgPurpleBall).convert_alpha()
                 
            # Si c'est la boule, on ne la redimensionne PAS (on garde la taille originale)
            if current_raw_img:
                self.image = current_raw_img 
                # On remet les offsets à 0 pour qu'elle soit alignée comme la verte
                self.offset_x = 0
                self.offset_y = 0

        # DESSIN FINAL
        winScreen.blit(self.image, (self.x + self.offset_x, self.y + self.offset_y))

    def collision(self):
        return math.sqrt((self.x - PlayerX)**2 + (self.y-PlayerY)**2)<60
# Disques
# --- FONCTIONS DISQUES ---
def spinLeft(px, py, tiles): 
    if math.sqrt((160 - px)**2 + (350-py)**2)<60:
        px, py = 160, 350
        img = pygame.image.load(imgPlayerSpindownright).convert_alpha()
        # Animation disque simple
        for _ in range(50):
            px+=5; py-=8
            draw_background()
            draw_pyramid(tiles) 
            winScreen.blit(img,(px,py))
            pygame.display.update()
            pygame.time.delay(20)
        return True, 460, 30
    return False, px, py

def spinRight(px, py, tiles): 
    if math.sqrt((760 - px)**2 + (350-py)**2)<60:
        px, py = 760, 350
        img = pygame.image.load(imgPlayerSpindownleft).convert_alpha()
        for _ in range(56):
            px-=5; py-=8
            draw_background()
            draw_pyramid(tiles) 
            winScreen.blit(img,(px,py))
            pygame.display.update()
            pygame.time.delay(20)
        return True, 460, 30
    return False, px, py


# --- Bouton d'acceuil ----


button_font = pygame.font.SysFont("Britannic Bold", 32)

btn_player = pygame.Rect(362, 430, 300, 55)
btn_ai = pygame.Rect(362, 500, 300, 55)

def draw_button(rect, text, active=False):
    mouse_pos = pygame.mouse.get_pos()
    hover = rect.collidepoint(mouse_pos)

    color_bg = (70, 120, 200, 220) if active else (40, 40, 60, 200)
    if hover:
        color_bg = (100, 160, 240, 240)

    surf = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(surf, color_bg, surf.get_rect(), border_radius=14)
    winScreen.blit(surf, rect.topleft)

    label = button_font.render(text, True, clrWhite)
    winScreen.blit(
        label,
        (
            rect.centerx - label.get_width() // 2,
            rect.centery - label.get_height() // 2
        )
    )



# --- MAIN ---
print("Game start")
init_stars()

# Petit helper: quitter proprement = ferme pygame + stop process terminal
def quit_game():
    try:
        pygame.quit()
    finally:
        raise SystemExit

end_it = False
blink = 0

# Permet un reset "épisode" sans toucher aux règles: on réinitialise les variables de run
request_reset_episode = False

while not end_it:
    draw_background()

    # --- PANNEAU CENTRAL ---
    panel = pygame.Surface((520, 480), pygame.SRCALPHA)
    pygame.draw.rect(panel, (20, 20, 30, 180), panel.get_rect(), border_radius=26)
    winScreen.blit(panel, (252, 130))

    # --- IMAGE ---
    PlayerSurf = pygame.image.load(imgPlayer)
    img_rect = PlayerSurf.get_rect()
    img_rect.center = (512, 260)
    winScreen.blit(PlayerSurf, img_rect)

    # --- TITRE ---
    title_font = pygame.font.SysFont("Britannic Bold", 64)
    glow = title_font.render("Q*BERT", True, (255, 255, 255))
    title = title_font.render("Q*BERT", True, clrYellow)
    winScreen.blit(glow, (512 - glow.get_width() // 2 + 3, 155))
    winScreen.blit(title, (512 - title.get_width() // 2, 150))

    grp_font = pygame.font.SysFont("Britannic Bold", 54)
    grp_glow = grp_font.render("Made by T-25", True, (255, 255, 255))
    grp = grp_font.render("Made by T-25", True, clrYellow)
    winScreen.blit(grp_glow, (512 - grp_glow.get_width() // 2 + 3, 355))
    winScreen.blit(grp, (512 - grp.get_width() // 2, 350))

    # --- BOUTONS ---
    draw_button(btn_player, "MODE JOUEUR", active=not AI_MODE)
    draw_button(btn_ai, "MODE IA", active=AI_MODE)

    # --- TEXTE CLIGNOTANT ---
    blink = (blink + 1) % 60
    if blink < 40:
        draw_text_shadow("CLICK TO START", myfont, clrRed, 512 - 110, 580)

    pygame.display.flip()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            quit_game()

        if event.type == pygame.KEYDOWN:
            if event.key == K_ESCAPE:
                quit_game()
            if event.key == K_TAB:
                AI_MODE = not AI_MODE

        if event.type == pygame.MOUSEBUTTONDOWN:
            if btn_player.collidepoint(event.pos):
                AI_MODE = False
            elif btn_ai.collidepoint(event.pos):
                AI_MODE = True
            else:
                end_it = True

sndQBStart.play()
time.sleep(3)

round_amt = 1
tile_states = {}
diskUsedleft = False
diskUsedright = False
ai_cooldown = 0
while lives != 0:
    # Reset épisode demandé depuis fin d'écran (R)
    if request_reset_episode:
        request_reset_episode = False
        # reset épisode = reset run courant, sans toucher aux règles de scoring globales
        tile_states = {}
        diskUsedleft = False
        diskUsedright = False

    snakemade = False
    BallList = []

    RunGame = True
    Win = False

    PlayerX, PlayerY = 460, 30
    loop = 0

    has_moved = False
    snake = None

    while RunGame:
        # Difficulté progressive
        enemy_speed = max(3, 10 - (round_amt - 1))
        coily_speed = max(6, 20 - (round_amt * 2))

        draw_background()
        draw_pyramid(tile_states)

        if loop == 120:
            snake = purple()
            snakemade = True

        fpsClock = pygame.time.Clock()

        targetX, targetY = PlayerX, PlayerY
        img_to_use = imgPlayer
        moved = False

        # 1. GESTION EVENTS (Quit/Reset/Toggle + inputs joueur)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_game()

            if event.type == pygame.KEYDOWN:
                # Quitter partout
                if event.key == K_ESCAPE:
                    quit_game()

                # Toggle mode partout
                if event.key == K_TAB:
                    AI_MODE = not AI_MODE

                # Reset épisode partout
                if event.key == K_r:
                    request_reset_episode = True
                    RunGame = False
                    Win = False
                    break

                # Si le mode IA est DÉSACTIVÉ, on joue au clavier
                if not AI_MODE:
                    if event.key in [K_KP4, K_u, K_LEFT]:
                        targetX -= 50; targetY -= 80; img_to_use = imgPlayerUpLeft; moved = True
                    elif event.key in [K_KP6, K_o, K_UP]:
                        targetX += 50; targetY -= 80; img_to_use = imgPlayerUpRight; moved = True
                    elif event.key in [K_KP1, K_j, K_DOWN]:
                        targetX -= 50; targetY += 80; img_to_use = imgPlayerDownLeft; moved = True
                    elif event.key in [K_KP3, K_l, K_RIGHT]:
                        targetX += 50; targetY += 80; img_to_use = imgPlayerDownRight; moved = True

        # si reset demandé, on sort immédiatement
        if request_reset_episode:
            continue

        # 2. LOGIQUE IA (Si activée)
        if AI_MODE:
            # Si l'IA est en "pause réflexion", on décrémente juste le compteur
            # et on laisse la boucle principale tourner (donc les ennemis bougent !)
            if ai_cooldown > 0:
                ai_cooldown -= 1
            else:
                # --- Le cerveau IA s'active ---
                progress_sum = 0
                for v in tile_states.values():
                    progress_sum += min(v, round_amt)

                completion_pct = progress_sum / (28 * round_amt)

                current_state = get_game_state(PlayerX, PlayerY, BallList, completion_pct, round_amt, tile_states)
                state_tensor = torch.tensor(current_state, dtype=torch.float32)

                with torch.no_grad():
                    output = brain(state_tensor)
                    import random
                    # Petit bruit aléatoire pour éviter les blocages
                    if random.random() < 0.05:
                        action = random.randint(0, 3)
                    else:
                        action = int(torch.argmax(output).item())

                # On applique l'action
                if action == 0:
                    targetX -= 50; targetY -= 80; img_to_use = imgPlayerUpLeft; moved = True
                elif action == 1:
                    targetX += 50; targetY -= 80; img_to_use = imgPlayerUpRight; moved = True
                elif action == 2:
                    targetX -= 50; targetY += 80; img_to_use = imgPlayerDownLeft; moved = True
                elif action == 3:
                    targetX += 50; targetY += 80; img_to_use = imgPlayerDownRight; moved = True
                
                # IMPORTANT : On définit le cooldown après une action.
                # L'IA attendra 3 frames (environ 0.1s) avant de rejouer.
                # Pendant ce temps, les ennemis bougeront.
                if moved:
                     ai_cooldown = 3

        if moved:
            has_moved = True

            completed_tiles = sum(1 for state in tile_states.values() if state == 2)
            current_score = (completed_tiles * 25) + totalScore

            current_img = pygame.image.load(img_to_use).convert_alpha()

            animate_jump((PlayerX, PlayerY), (targetX, targetY), current_img,
                         tile_states, BallList, snake, snakemade,
                         current_score, round_amt, lives)

            # --- LOGIQUE COLORIAGE (inchangée) ---
            valid_move = False
            if 30 <= targetY <= 510:
                if targetY > targetX * 8 / 5 - 766 and targetY > targetX * (-8) / 5 + 686:
                    valid_move = True

            if valid_move:
                key = (targetX, targetY)
                current_state = tile_states.get(key, 0)

                if round_amt == 1:
                    tile_states[key] = 2
                else:
                    if current_state < 2:
                        tile_states[key] = current_state + 1

            PlayerX, PlayerY = targetX, targetY
            imgPlayer = img_to_use

        # Dessin Joueur
        PlayerSurf = pygame.image.load(imgPlayer).convert_alpha()
        winScreen.blit(PlayerSurf, (PlayerX, PlayerY))

        # Disques
        if not diskUsedleft:
            winScreen.blit(PlayerSpin, (160, 390))
            spun, nx, ny = spinLeft(PlayerX, PlayerY, tile_states)
            if spun: PlayerX, PlayerY = nx, ny; diskUsedleft = True
        elif PlayerX == 160 and PlayerY == 350:
            sndQBDeath1.play(); winScreen.blit(PlayerSwear, (PlayerX, PlayerY)); RunGame = False

        if not diskUsedright:
            winScreen.blit(PlayerSpin, (780, 390))
            spun, nx, ny = spinRight(PlayerX, PlayerY, tile_states)
            if spun: PlayerX, PlayerY = nx, ny; diskUsedright = True
        elif PlayerX == 760 and PlayerY == 350:
            sndQBDeath1.play(); winScreen.blit(PlayerSwear, (PlayerX, PlayerY)); RunGame = False

        # Mort Chute
        if PlayerY < PlayerX * 8 / 5 - 706 or (PlayerY < PlayerX * (-8) / 5 + 766 and not (PlayerX == 160 or PlayerX == 760)) or PlayerY > 510:
            if not (diskUsedleft and PlayerX == 460) and not (diskUsedright and PlayerX == 460):
                sndQBDeath1.play(); winScreen.blit(PlayerSwear, (PlayerX - 20, PlayerY - 50))
                pygame.display.update(); time.sleep(1); RunGame = False

        # --- LOGIQUE DE COLORIAGE ET LEVEL 2 (inchangée) ---
        on_cube = False
        if 30 <= PlayerY <= 510:
            if PlayerY > PlayerX * 8 / 5 - 766 and PlayerY > PlayerX * (-8) / 5 + 686:
                on_cube = True

        if on_cube and has_moved:
            current_state = tile_states.get((PlayerX, PlayerY), 0)

            if round_amt == 1:
                if current_state != 2:
                    tile_states[(PlayerX, PlayerY)] = 2
            else:
                if current_state < 2:
                    pass

            key = (PlayerX, PlayerY)
            if round_amt == 1:
                tile_states[key] = 2
            else:
                if tile_states.get(key, 0) < 2:
                    if tile_states.get(key, 0) == 0:
                        tile_states[key] = 1
                    pass

        count_completed = sum(1 for state in tile_states.values() if state == 2)
        if count_completed == 28:
            sndQBWin.play()
            RunGame = False; Win = True

        score = (count_completed * 25) + totalScore
        draw_hud(score, round_amt, lives)

        loop += 1
        if snakemade: snake.update(coily_speed)
        if loop * round_amt % 120 == 0: BallList.append(ball())

        for b in BallList:
            if b.collision():
                sndQBDeath1.play(); winScreen.blit(PlayerSwear, (PlayerX, PlayerY)); RunGame = False
            b.update(enemy_speed)

        if snakemade and snake.collision():
            sndQBDeath1.play(); winScreen.blit(PlayerSwear, (PlayerX, PlayerY)); RunGame = False

        pygame.display.update()
        fpsClock.tick(30)

    if lives == 0:
        break

    screen_center_x = 512
    screen_center_y = 384

    if Win:
        totalScore += (sum(1 for s in tile_states.values() if s == 2) * 25)
        round_amt += 1

        tile_states = {}
        diskUsedleft = False
        diskUsedright = False

        wait = True
        while wait:
            winScreen.fill((200, 200, 100))
            rect_img = imgWin.get_rect()
            rect_img.center = (screen_center_x, screen_center_y)
            winScreen.blit(imgWin, rect_img)

            txt_win = "ROUND CLEARED!"
            w_text, h_text = myfont.size(txt_win)
            draw_text_shadow(txt_win, myfont, clrRed, int(screen_center_x - w_text / 2), 100)

            # Indications touches
            info = "TAB: switch mode | R: reset | ESC: quit"
            w_i, h_i = myfont.size(info)
            draw_text_shadow(info, myfont, clrWhite, int(screen_center_x - w_i / 2), 620)

            txt_click = "Click to continue"
            w_text2, h_text2 = myfont.size(txt_click)
            draw_text_shadow(txt_click, myfont, clrWhite, int(screen_center_x - w_text2 / 2), 660)

            pygame.display.flip()
            for e in pygame.event.get():
                if e.type == QUIT:
                    quit_game()
                if e.type == KEYDOWN:
                    if e.key == K_ESCAPE:
                        quit_game()
                    if e.key == K_TAB:
                        AI_MODE = not AI_MODE
                    if e.key == K_r:
                        request_reset_episode = True
                        wait = False
                if e.type == MOUSEBUTTONDOWN:
                    wait = False

    else:
        lives -= 1
        if lives > 0:
            time.sleep(2)
            # écran fin de vie (optionnel) : ici, on continue direct
        else:
            sndQBDeath2.play()
            time.sleep(1)

            wait = True
            while wait:
                winScreen.fill((100, 50, 50))
                rect_lose = imgLose.get_rect()
                rect_lose.center = (screen_center_x, screen_center_y)
                winScreen.blit(imgLose, rect_lose)

                txt_lose = "GAME OVER"
                w_text, h_text = myfont.size(txt_lose)
                draw_text_shadow(txt_lose, myfont, clrWhite, int(screen_center_x - w_text / 2), 100)

                # Indications touches
                info = "TAB: switch mode | R: reset | ESC: quit"
                w_i, h_i = myfont.size(info)
                draw_text_shadow(info, myfont, clrWhite, int(screen_center_x - w_i / 2), 620)

                txt_exit = "Click to exit"
                w_text2, h_text2 = myfont.size(txt_exit)
                draw_text_shadow(txt_exit, myfont, clrWhite, int(screen_center_x - w_text2 / 2), 660)

                pygame.display.flip()
                for e in pygame.event.get():
                    if e.type == QUIT:
                        quit_game()
                    if e.type == KEYDOWN:
                        if e.key == K_ESCAPE:
                            quit_game()
                        if e.key == K_TAB:
                            AI_MODE = not AI_MODE
                        if e.key == K_r:
                            request_reset_episode = True
                            lives = 3
                            round_amt = 1
                            totalScore = 0
                            tile_states = {}
                            diskUsedleft = False
                            diskUsedright = False
                            wait = False
                    if e.type == MOUSEBUTTONDOWN:
                        quit_game()

# si on sort de la boucle (lives==0 ou end), on quitte proprement
quit_game()
