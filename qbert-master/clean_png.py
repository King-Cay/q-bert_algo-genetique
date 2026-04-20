import os
from PIL import Image

# Le dossier où sont tes images
dossier_images = './qbert-master/'

print(f"Nettoyage des images dans {dossier_images}...")

files = os.listdir(dossier_images)

for file in files:
    if file.endswith(".png"):
        chemin_complet = os.path.join(dossier_images, file)
        try:
            # On ouvre l'image
            img = Image.open(chemin_complet)
            
            # On charge les données pour être sûr
            img.load()
            
            # On sauvegarde en écrasant le fichier, 
            # l'option icc_profile=None supprime le profil corrompu
            img.save(chemin_complet, icc_profile=None)
            print(f"[OK] Corrigé : {file}")
            
        except Exception as e:
            print(f"[ERREUR] Impossible de traiter {file} : {e}")

print("Terminé ! Relance ton jeu Qbert.")