import argparse
import numpy as np
import pygad
import torch
import torch.nn as nn
import qbert_entrainement as game_env  

# -------------------------
# PARAMÈTRES GA / NN
# -------------------------
DEFAULT_POP = 250
DEFAULT_GENS = 250
DEFAULT_PARENTS = 20
DEFAULT_HIDDEN = 64

N_INPUTS = 10   
N_OUTPUTS = 4

WEIGHTS_PATH = "qbert_best_weights.npy"

best_fitness_ever = -1e18


# -------------------------
# MODÈLE
# -------------------------
def create_model(n_inputs=N_INPUTS, n_hidden=DEFAULT_HIDDEN, n_outputs=N_OUTPUTS):
    # Pas de Softmax ici: on travaille avec logits, et on prend argmax.
    return nn.Sequential(
        nn.Linear(n_inputs, n_hidden),
        nn.ReLU(),
        nn.Linear(n_hidden, n_hidden),
        nn.ReLU(),
        nn.Linear(n_hidden, n_outputs),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def vector_to_model(model: nn.Module, vector: np.ndarray) -> None:
    """Copie un vecteur (np.ndarray) dans les paramètres torch du modèle."""
    offset = 0
    vector = np.asarray(vector, dtype=np.float32)
    for param in model.parameters():
        n = param.numel()
        chunk = vector[offset:offset + n]
        param.data = torch.from_numpy(chunk).view(param.shape).float()
        offset += n


# -------------------------
# SIMULATION (évaluation d'un individu)
# -------------------------
def run_episode(model: nn.Module, max_steps=600, epsilon=0.00, seed=None):
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    env = game_env.QbertEnv()
    state = env.reset()
    total_reward = 0.0
    done = False
    steps = 0

    while not done and steps < max_steps:
        st = torch.tensor(state, dtype=torch.float32)

        with torch.no_grad():
            logits = model(st)

        if epsilon > 0.0 and np.random.rand() < epsilon:
            action = np.random.randint(0, 4)
        else:
            action = int(torch.argmax(logits).item())

        reward, done = env.step(action)
        total_reward += float(reward)
        state = env.get_state()
        steps += 1

    return total_reward, env


# -------------------------
# FITNESS (GA)
# -------------------------
# modèle "référence" réutilisé pour éviter de réallouer à chaque appel fitness
model_ref = create_model()
model_ref.eval()


def compute_progress(env: game_env.QbertEnv) -> int:
    """
    Mesure de progression cohérente avec le qenv triangulaire:
    somme des min(visites, required_passes) sur les 28 tuiles.
    Au niveau 1 -> max = 28
    Au niveau 2 -> max = 56
    """
    prog = 0
    for r in range(game_env.N_ROWS):
        for c in range(r + 1):
            prog += min(env.tile_counter[r][c], env.required_passes)
    return prog


def fitness_func(ga_instance, solution, sol_idx):
    """
    Fitness = total_reward + bonus progression + bonus niveau 2
    + petites pénalités anti-triche (immobile / mort instant).
    """
    global model_ref

    vector_to_model(model_ref, solution)
    total_reward, env = run_episode(model_ref, max_steps=600, epsilon=0.0)

    progress = compute_progress(env)

    # Bonus progression 
    fitness = total_reward + progress * 3.0

    # Bonus si niveau 2 atteint 
    if env.level >= 2:
        fitness += 200.0

    if progress < 2 and env.steps < 10:
        fitness -= 5000.0

    return float(fitness)


# -------------------------
# CALLBACK (log + sauvegarde)
# -------------------------
def callback_generation(ga_instance):
    global best_fitness_ever

    sol, fitness, _ = ga_instance.best_solution()
    gen = ga_instance.generations_completed

    print(f"Gen {gen:4d} | Best Gen: {fitness:8.1f} | Record: {best_fitness_ever:8.1f}")

    if fitness > best_fitness_ever:
        best_fitness_ever = fitness
        np.save(WEIGHTS_PATH, sol)
        print(f">>> NOUVEAU RECORD — sauvegarde {WEIGHTS_PATH} <<<")


# -------------------------
# TRAIN
# -------------------------
def train(pop=DEFAULT_POP, gens=DEFAULT_GENS, parents=DEFAULT_PARENTS, hidden=DEFAULT_HIDDEN, seed=0):
    global model_ref, best_fitness_ever

    np.random.seed(seed)
    torch.manual_seed(seed)

    # reconstruit model_ref si hidden change
    model_ref = create_model(n_hidden=hidden)
    model_ref.eval()

    num_genes = count_parameters(model_ref)

    print("===================================")
    print(" DÉMARRAGE NEURO-ÉVOLUTION Q*BERT")
    print("===================================")
    print(f"Paramètres NN : {num_genes}")
    print(f"Population    : {pop}")
    print(f"Générations   : {gens}")
    print("-----------------------------------")

    best_fitness_ever = -1e18

    ga = pygad.GA(
        num_generations=gens,
        sol_per_pop=pop,
        num_parents_mating=parents,
        num_genes=num_genes,
        init_range_low=-1.0,
        init_range_high=1.0,
        fitness_func=fitness_func,
        on_generation=callback_generation,
        mutation_percent_genes=15,
        parent_selection_type="tournament",
        keep_parents=2,
        crossover_type="single_point",
        mutation_type="random",
    )

    ga.run()

    print("===================================")
    print(" ENTRAINEMENT TERMINÉ")
    print("===================================")
    print(f"Record final : {best_fitness_ever:.3f}")


# -------------------------
# EVAL (sans pygame)
# -------------------------
def eval_best(episodes=10, hidden=DEFAULT_HIDDEN, epsilon=0.02):
    model = create_model(n_hidden=hidden)
    model.eval()

    try:
        w = np.load(WEIGHTS_PATH)
    except FileNotFoundError:
        print(f"Erreur: {WEIGHTS_PATH} introuvable. Lance d'abord --mode train")
        return

    # Vérification dimension
    expected = count_parameters(model)
    if w.shape[0] != expected:
        print(f"ERREUR: poids shape {w.shape} != nb params modèle {expected}")
        print("=> hidden ou N_INPUTS pas identiques entre train et eval.")
        return

    vector_to_model(model, w)

    scores = []
    progresses = []
    levels = []

    for i in range(episodes):
        total_reward, env = run_episode(model, max_steps=800, epsilon=epsilon, seed=i)
        prog = compute_progress(env)
        scores.append(total_reward)
        progresses.append(prog)
        levels.append(env.level)
        print(f"Ep {i+1:02d}: reward={total_reward:8.1f} | progress={prog:3d} | level={env.level}")

    print("-----------------------------------")
    print(f"Reward mean: {np.mean(scores):.2f} ± {np.std(scores):.2f}")
    print(f"Progress mean: {np.mean(progresses):.2f}")
    print(f"Level>=2 rate: {np.mean([1 if l>=2 else 0 for l in levels])*100:.1f}%")


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--pop", type=int, default=DEFAULT_POP)
    parser.add_argument("--gens", type=int, default=DEFAULT_GENS)
    parser.add_argument("--parents", type=int, default=DEFAULT_PARENTS)
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=0.02)
    args = parser.parse_args()

    if args.mode == "train":
        train(pop=args.pop, gens=args.gens, parents=args.parents, hidden=args.hidden, seed=args.seed)
    else:
        eval_best(episodes=args.episodes, hidden=args.hidden, epsilon=args.epsilon)
