# Qui est sur la photo ? Identifier les animaux des pièges photographiques en Afrique

[English](README.md) · **Français**

Les caméras des parcs prennent des millions de photos et, au Serengeti, environ 3 sur 4 sont vides. Ce projet trouve les photos avec un animal et donne son nom : 10 espèces, ou « vide ». Sur 46 caméras que les modèles n'ont jamais vues, le score (macro-F1) est passé de **0,780** dans mon projet de classe à **0,931**.

[![Démo : le système trouve, découpe et nomme les animaux sur de vraies photos](docs/media/demo-fr.gif)](docs/media/demo-fr.gif)

La démo de 76 secondes se lance ci-dessus, avec de vraies photos et de vraies réponses du modèle. Fichier vidéo plus net : [français](https://github.com/Maxonemon/camera-trap-animal-id/raw/main/docs/media/demo-fr.mp4) · [anglais](https://github.com/Maxonemon/camera-trap-animal-id/raw/main/docs/media/demo-en.mp4)

## Comment ça marche

1. **Trouver l'animal.** MegaDetector, un modèle ouvert entraîné sur des photos de pièges photographiques, dessine un cadre autour de chaque animal, personne ou véhicule.
2. **Le nommer.** Un modèle ConvNeXt-Tiny que j'ai entraîné regarde chaque animal découpé et donne une espèce.
3. **Voter.** Une caméra prend jusqu'à 3 photos de suite. Les photos votent ensemble : une photo floue compte donc moins.
4. **Combiner.** Un second ConvNeXt-Tiny regarde la photo entière. La moyenne des deux (60 % / 40 %) donne le meilleur score, car ils ne font pas les mêmes erreurs.

![Un gnou au loin : le modèle du projet de classe disait bubale, le nouveau système dit gnou](docs/media/example-fr.jpg)

## Résultats

Toutes les lignes utilisent le même jeu de test : environ 15 000 événements de 46 caméras gardées hors de l'entraînement. Le macro-F1 est la moyenne des scores des 11 classes : chaque espèce compte autant. 1,0 est parfait.

| Étape | Macro-F1 de test |
|---|---|
| Petit CNN entraîné de zéro | 0,482 |
| ResNet-50, photo recadrée en carré (projet de classe) | 0,780 |
| ResNet-50, **photo entière** | 0,875 |
| ResNet-50, photo entière, meilleure recette d'entraînement | 0,897 |
| **ConvNeXt-Tiny**, photo entière | 0,911 |
| ConvNeXt-Tiny sur les animaux découpés, avec vote | 0,910 |
| **Moyenne des deux derniers** | **0,931** |

Dans la moyenne finale, le modèle « photo entière » regarde aussi chaque photo en miroir ; seul, il obtient alors 0,915. Le gain par rapport à lui est de +0,016 (intervalle à 95 % : +0,003 à +0,032, en rééchantillonnant les caméras).

Ce que j'ai appris :

- **Le plus grand gain ne vient pas d'un plus gros modèle.** Le recadrage en carré coupait environ un tiers de chaque photo, et certains animaux avec. Utiliser la photo entière a donné +0,09.
- **Le détecteur seul ne gagne pas.** Les découpes avec vote font seulement jeu égal avec la photo entière. Le gain vient de la combinaison.
- **Il faut séparer par caméra, pas par photo.** Les photos d'une même caméra ont le même décor : un tirage au hasard peut donner un score trop beau.

### Test sur des cartes mémoire

J'ai aussi lancé l'outil pour les rangers sur 396 photos en taille réelle, venant de 3 cartes mémoire, comme le ferait un parc. Il utilise les étapes 1 à 3.

| | Résultat |
|---|---|
| Événements avec animal : bonne espèce | 84 sur 90 |
| Événements avec animal manqués | 1 sur 90 |
| Événements vides reconnus comme vides | 52 sur 63 |
| Photos qu'un ranger peut ignorer | 120 sur 396 |
| Vitesse sur un GPU T4 | 0,46 s par photo |

## Essayer

Le tableau de bord marche sur un ordinateur portable normal, sans GPU. Il utilise le modèle du projet de classe (0,780), inclus ici.

```bash
git clone https://github.com/Maxonemon/camera-trap-animal-id.git
cd camera-trap-animal-id/dashboard
pip install streamlit onnxruntime pillow numpy pandas
streamlit run app.py
```

Ajoutez des photos de pièges photographiques. Quand le modèle n'est pas sûr, il envoie la photo à un humain. L'interface est en anglais.

Pour réentraîner les modèles du projet de classe, lancez `pip install -r requirements.txt`, puis `python code.py --quick` pour un essai court ou `python code.py` pour tout refaire (3 à 5 heures avec un GPU). Le script télécharge lui-même les données. Pour le système final, suivez [pipeline/README.md](pipeline/README.md) (en anglais). Ses poids entraînés ne sont pas dans ce dépôt : l'outil pour cartes mémoire demande donc d'abord un entraînement.

## Limites

- **Il ne connaît que 10 espèces du Serengeti.** Un animal inconnu reçoit un mauvais nom : des babouins et des hyènes ont été appelés phacochère ou buffle, et un seul de ces 7 événements a été signalé à vérifier.
- **L'impala (0,85), la gazelle de Grant (0,87) et les photos vides (0,89)** sont les classes les plus faibles.
- **Chaque modèle a été entraîné une seule fois** : de petits écarts entre les lignes peuvent être dus au hasard.
- **La détection des personnes** n'a été testée que sur une personne, dans un autre jeu de données (30 rafales trouvées sur 30).

Prochain objectif : un pilote pour le parc national du Niokolo-Koba, au Sénégal. Le détecteur et l'outil peuvent être réutilisés, mais le modèle d'espèces doit être réentraîné sur des photos du parc.

## Contenu du dépôt

| Chemin | Contenu |
|---|---|
| [`HANDOFF.fr.md`](HANDOFF.fr.md) | Toute l'histoire : étapes, décisions, résultats et problèmes ouverts |
| [`pipeline/`](pipeline/) | Système final et outil pour cartes mémoire |
| [`experiments/`](experiments/) | Chaque comparaison, avec le code et les résultats |
| [`code.py`](code.py) | Le projet de classe en un seul fichier |
| [`dashboard/`](dashboard/) | Application Streamlit et son modèle |
| [`results/`](results/) | Graphiques du projet de classe |
| [`docs/class-report.pdf`](docs/class-report.pdf) | Rapport de classe (décembre 2026, avant les améliorations, en anglais) |

## Crédits

Réalisé par [Maguette Sall](https://github.com/Maxonemon), en informatique à DAUST (Sénégal), à partir du cours de Deep Learning (CS-4212). J'ai utilisé Claude (Anthropic) pour écrire la plus grande partie du code et lancer les expériences ; le rapport de classe donne tous les détails.

Photos et étiquettes : [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) (Swanson et al., 2015), via LILA BC, licence CDLA-Permissive 1.0. Détecteur : [MegaDetector](https://github.com/agentmorris/MegaDetector) v5a, lancé avec le paquet [SpeciesNet](https://github.com/google/cameratrapai) de Google. Mon code est sous [licence MIT](LICENSE).
