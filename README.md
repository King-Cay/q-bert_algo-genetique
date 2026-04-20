# Q*bert - Clone Arcade & IA Neuro-Évolutive

Une reproduction du célèbre jeu d'arcade **Q*bert**, développée dans le cadre d'un projet de lycée.Ce projet écrit en Python inclut une boucle de jeu complète, des effets sonores, des animations, ainsi qu'une Intelligence Artificielle intégrée entraînée via un Algorithme Génétique (PyGAD + PyTorch)[cite: 1, 2, 92].

Le projet permet de jouer manuellement ou de regarder un réseau de neurones apprendre et jouer de manière autonome.

## 📸 Aperçu

Écran d'accueil           |  Jeu en cours
:-------------------------:|:-------------------------:
![](./qbert-master/images/mainPage.png)      |  ![](./qbert-master/images/game.png)

## ✨ Fonctionnalités

* **Reproduction Arcade :**
    * Rendu isométrique de la pyramide et gestion des collisions[cite: 1].
    * Ennemis classiques : Boules rouges, boules vertes et "Coily" (le serpent violet).
    * Mécaniques de jeu : Changement de couleur des tuiles, disques volants, vies et score.
    * Sons et animations (sauts, chute, victoire/défaite).
* **Intelligence Artificielle :**
    * **Neuro-évolution :** Utilise un Algorithme Génétique (GA) pour faire évoluer un réseau de neurones.
    * **Inférence en jeu :** Basculez entre le mode Joueur et le mode IA instantanément.
    * **Entraînement optimisé :** Environnement sans rendu graphique ("headless") pour accélérer l'apprentissage[cite: 91, 92].

## 🛠️ Installation

1.  **Cloner le dépôt :**
    ```bash
    git clone https://github.com/King-Cay/q-bert_algo-genetique.git
    ```

2.  **Créer et lancer la venv :**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Installer les dépendances :**
    Ce projet nécessite Python 3.8+ et plusieurs bibliothèques (Pygame, PyTorch, PyGAD, etc.) listées dans le fichier requis.
    ```bash
    pip install -r requirements.txt
    ```

4.  **Corriger les images (Optionnel) :**
    Si vous rencontrez des erreurs liées à "libpng" ou aux profils ICC au lancement, exécutez le script de nettoyage inclus:
    ```bash
    python3 clean_png.py
    ```

## 🎮 Comment Jouer

Lancez le fichier principal du jeu :

    ```bash
    Python3 Qbert.py
    ```

### ⌨️ Contrôles

Le jeu supporte plusieurs configurations de touches pour s'adapter à votre clavier (Flèches, Pavé numérique ou Lettres).

| Touche | Action |
| :--- | :--- |
| **Flèches Directionnelles** | **←** (Haut-Gauche), **↑** (Haut-Droite), **↓** (Bas-Gauche), **→** (Bas-Droite) |
| **TAB** | Activer / Désactiver le Mode IA (Intelligence Artificielle) |
| **R** | Réinitialiser la manche actuelle (Reset) |
| **ECHAP (Esc)** | Quitter le jeu immédiatement |

# 🧠 Entraînement de l'IA (Neuro-évolution)

L'intelligence artificielle de ce projet repose sur la **neuro-évolution**. Nous n'utilisons pas d'apprentissage par renforcement classique (comme le Q-Learning ou PPO), mais un **Algorithme Génétique** qui fait évoluer les poids d'un Réseau de Neurones artificiels.

## 1. Architecture du Réseau de Neurones

Le "cerveau" de l'IA est un réseau de neurones dense (Feed-Forward) codé avec **PyTorch**.

* **Entrée (Input Layer) :** 10 neurones (Le vecteur d'état du jeu).
* **Couches Cachées (Hidden Layers) :** 2 couches de 64 neurones avec activation `ReLU`.
* **Sortie (Output Layer) :** 4 neurones (correspondant aux 4 directions diagonales). L'action choisie est celle ayant la valeur d'activation la plus élevée (`argmax`).

### Le Vecteur d'État (Inputs)
L'IA ne "voit" pas l'écran pixel par pixel. Elle reçoit une version simplifiée et normalisée de l'état du jeu (10 valeurs flottantes):
1.  **Pos X Joueur** (normalisé).
2.  **Pos Y Joueur** (normalisé).
3.  **Distance X Ennemi** (vecteur vers le danger le plus proche).
4.  **Distance Y Ennemi**.
5.  **Progression** (Pourcentage de tuiles colorées).
6.  **Niveau** actuel (Round).
7.  **Voisin Haut-Gauche** : Valeur indiquant si la case est sûre, vide ou contient un ennemi.
8.  **Voisin Haut-Droite**.
9.  **Voisin Bas-Gauche**.
10. **Voisin Bas-Droite**.

*Valeurs des voisins : `1.0` (utile), `-0.5` (déjà visité), `-0.8` (ennemi proche), `-1.0` (vide/chute)*.

## 2. Algorithme Génétique (GA)

L'entraînement est géré par la bibliothèque **PyGAD**. Le processus simule la sélection naturelle :

1.  **Population Initiale :** On génère 250 réseaux de neurones avec des poids aléatoires.
2.  **Évaluation :** Chaque IA joue une partie dans un environnement accéléré (sans rendu graphique) via `qbert_entrainement.py`.
3.  **Sélection :** Les meilleurs individus (ceux avec le plus haut score de "Fitness") sont sélectionnés.
4.  **Croisement & Mutation :** Les "parents" mélangent leurs "gènes" (poids du réseau) et subissent de légères mutations aléatoires (15%) pour créer la génération suivante.
5.  **Répétition :** Ce cycle se répète sur 250 générations (par défaut).

### Fonction de Fitness (Récompense)
Pour qu'une IA soit considérée comme "performante", elle doit maximiser son score de Fitness, calculé ainsi :

* **Score de base :** Total des récompenses accumulées pendant l'épisode.
* **Bonus de progression :** `Progression * 3.0`.
* **Bonus de niveau :** `+200` si le niveau 2 est atteint.
* **Pénalité Anti-Stagnation :** `-5000` si l'IA meurt trop vite sans avoir progressé (évite les IA qui ne bougent pas).

### Système de Récompenses (Rewards)
Lors de la simulation, l'IA reçoit des points pour ses actions:
*  **+5.0** : Colorier une nouvelle tuile.
*  **+10.0** : Terminer le niveau.
*  **-0.2** : Revenir sur une tuile déjà validée.
*  **-0.5** : "Jitter" (faire des allers-retours inutiles sur place).
*  **-2.0** : "Camping" (rester immobile trop longtemps).
*  **-500** : Toucher un ennemi.
*  **-1000** : Tomber de la pyramide.

## 3. Lancer l'Entraînement

Pour démarrer une session d'entraînement (attention, cela peut être long selon votre CPU) :

```bash
python entraine_qbert_ga.py --mode train --gens 200 --pop 100

```

## 4. Mention 

Ce projet a été fait dans le cadre d'un projet de groupe en IA de Télécom Nancy. Le groupe était composé de 
    _ Saidou Abdou Yacine
    _ Sidi Mohamed Kanzi-Belghiti
    _ Mlih Ali