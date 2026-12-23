# Passation : tout ce qui a été fait dans ce projet

[English](HANDOFF.md) · **Français** · [Retour au README](README.fr.md)

Dernière mise à jour : 23 décembre 2026. Cette page s'adresse à toute personne qui reprend le projet ou veut savoir d'où vient chaque chiffre.

## Où en est le projet

- Le meilleur résultat est un macro-F1 de test de **0,931** (exactitude 0,934), avec la moyenne de deux modèles ConvNeXt-Tiny. Le projet de classe avait 0,780.
- L'outil pour les rangers fonctionne : un dossier de photos entre, un tableau sort. Il a été testé sur 396 vraies photos. Il utilise seulement le modèle sur animaux découpés (0,910), pas la moyenne.
- Le tableau de bord utilise encore le modèle du projet de classe (0,780).
- Rien n'a encore été testé sur des photos du Niokolo-Koba.

## Les données

| | |
|---|---|
| Source | Snapshot Serengeti v2.1, LILA BC, 11 saisons, 225 caméras |
| Sélection | 59 999 événements : environ 5 000 pour chacun des 10 animaux les plus fréquents, 10 000 vides. 59 973 photos téléchargées, 26 échecs |
| Classes | buffle, éléphant, vide, gazelle de Grant, gazelle de Thomson, girafe, bubale, impala, phacochère, gnou, zèbre |
| Test | 15 058 événements de 46 caméras (les caméras « val » officielles de LILA). Jamais utilisés pour entraîner ni pour choisir un réglage |
| Entraînement et validation | Les 179 autres caméras |

Un événement est un déclenchement de la caméra, avec 1 à 3 photos. Les premières expériences utilisent la photo du milieu.

Problèmes trouvés et corrigés :

- **Deux orthographes** pour le même animal dans les étiquettes. Tous les noms sont maintenant en minuscules.
- **Photos de nuit.** Les reconnaître par les couleurs ne marchait pas (2,8 % trouvées). L'heure des étiquettes donne la vraie part : 17,8 %.
- **Le bandeau.** Chaque photo a une bande avec la marque de la caméra et la date : un modèle pourrait apprendre la caméra au lieu de l'animal. La bande est coupée ou noircie.
- **Photos abîmées.** Un fichier incomplet a arrêté un calcul de 6 heures. Ces fichiers sont maintenant lus autant que possible, ou ignorés.

## Ce qui a été essayé, dans l'ordre

| N° | Changement | Macro-F1 de test | Code |
|---|---|---|---|
| 1 | Petit CNN entraîné de zéro | 0,482 | `code.py` |
| 2 | ResNet-50, recadrage central de 224 px | 0,780 | `code.py` |
| 3 | Vision Transformer (ViT-B/16) | 0,771 | `code.py` |
| 4 | ResNet-50, photo entière en 234 x 341 | 0,875 | `experiments/exp_input.py` |
| 5 | Idem, moyenne des photos d'un événement au test | 0,889 | `experiments/exp_input.py` |
| 6 | Idem, entraîné sur toutes les photos de chaque événement | 0,893 | `experiments/exp_input.py` |
| 7 | ResNet-50, photo entière en 448 x 653 (entraînement 3,5 fois plus long) | 0,898 | `experiments/exp_input.py` |
| 8 | ResNet-50 avec une meilleure recette d'entraînement | 0,897 | `experiments/exp3_stronger_recipe.py` |
| 9 | EfficientNetV2-S, même recette | 0,908 | `experiments/exp3_stronger_recipe.py` |
| 10 | ConvNeXt-Tiny, même recette (0,915 avec les photos en miroir) | 0,911 | `experiments/exp3_stronger_recipe.py` |
| 11 | Découpes MegaDetector + ResNet-50, mélangé avec la photo entière | 0,905 | `experiments/exp2_two_stage.py` |
| 12 | SpeciesNet de Google, sans entraînement, limité à nos 10 animaux | 0,876 | `experiments/exp2_two_stage.py` |
| 13 | Découpes MegaDetector + ConvNeXt-Tiny, une photo | 0,895 | `pipeline/` étapes 1 à 3 |
| 14 | Idem, avec vote sur l'événement | 0,910 | `pipeline/` étape 4 |
| 15 | **60 % de la ligne 14 + 40 % de la ligne 10** | **0,931** | `pipeline/` étape 5 |

SpeciesNet a probablement vu des photos du Serengeti pendant son propre entraînement : son score est peut-être trop haut. Le même doute existe pour MegaDetector, dans une moindre mesure.

La meilleure recette comprend : montée puis baisse en cosinus du taux d'apprentissage, lissage des étiquettes à 0,1, TrivialAugment, effacement aléatoire et moyenne des poids (EMA).

## Pourquoi ces choix

- **Le macro-F1 comme score principal.** Chaque espèce compte autant : un modèle ne peut pas paraître bon grâce aux seuls animaux fréquents.
- **Des caméras différentes pour l'entraînement et le test.** Un parc installera de nouvelles caméras ; le test doit donc utiliser des caméras jamais vues.
- **Le poids 60/40.** Il a été choisi sur 1 107 événements de validation, venant de 4 caméras qu'aucun des deux modèles n'a vues. Tout poids entre 50 % et 70 % donne le même score à 0,003 près.
- **Le seuil de 0,2 pour les personnes.** Pour un parc, manquer une personne est pire qu'une fausse alerte.

## Le modèle final, classe par classe

| Classe | F1 | Classe | F1 |
|---|---|---|---|
| Girafe | 0,97 | Phacochère | 0,95 |
| Zèbre | 0,97 | Gnou | 0,94 |
| Éléphant | 0,96 | Gazelle de Thomson | 0,91 |
| Bubale | 0,96 | Vide | 0,89 |
| Buffle | 0,95 | Gazelle de Grant | 0,87 |
| | | Impala | 0,85 |

## L'outil pour cartes mémoire

```bash
pip install -r pipeline/requirements.txt
python pipeline/stage4_inference.py folder --input /chemin/vers/carte --output resultats.csv --run /chemin/vers/stage3/convnext_t
```

Il écrit un tableau par photo et un par événement : personne, animal, véhicule ou vide, l'espèce, la confiance, et une marque « à vérifier ». Les photos du même dossier prises à moins de 30 secondes d'écart forment un événement. Une fois les poids de MegaDetector sur l'ordinateur, il n'a pas besoin d'internet.

Résultats sur 396 photos : bonne espèce pour 84 événements avec animal sur 90, 1 animal manqué, 52 événements vides reconnus sur 63, 120 photos à ignorer. `pipeline/ranger_test.py` refait ce test.

Les personnes n'ont pas pu être testées sur le Serengeti, car LILA a retiré ces photos pour la vie privée. Sur un autre jeu de données LILA, avec une personne consentante, l'outil a trouvé les 30 rafales où elle apparaît, sans fausse alerte sur 50 autres.

## Où sont les modèles entraînés

| Modèle | Emplacement |
|---|---|
| ResNet-50 du projet de classe | `dashboard/model.onnx`, dans ce dépôt |
| ConvNeXt-Tiny sur animaux découpés (`best.pt`, 111 Mo) | Notebook Kaggle privé `fork-of-notebook0852af9561`, sortie `pipeline/stage3/convnext_t` |
| ConvNeXt-Tiny sur photos entières | Notebook Kaggle privé `notebook6c3383ba8d`, sortie `exp3` |

Les notebooks Kaggle appartiennent à Maguette. Il faut copier les deux fichiers ConvNeXt en lieu sûr : sans eux, l'entraînement est à refaire (environ 15 heures de GPU pour le système complet).

## Problèmes connus

1. **Un animal inconnu reçoit un mauvais nom.** Le modèle doit choisir parmi 10 espèces. Sur 7 événements avec un autre animal, un seul a été signalé à vérifier.
2. **Les deux gazelles** sont confondues environ 7 % du temps, avec tous les modèles « photo entière » essayés.
3. **Un seul entraînement par modèle.** Les écarts de moins de 0,015 environ ne sont pas prouvés.
4. **L'outil pour rangers utilise un seul modèle.** Ajouter le modèle « photo entière » devrait aider, mais ce n'est pas testé sur les cartes mémoire.

## La suite

1. Obtenir des photos étiquetées du Niokolo-Koba et réentraîner le modèle d'espèces. Six des dix espèces d'ici ne vivent pas dans ce parc.
2. En attendant, ne faire confiance là-bas qu'à la réponse « animal, personne ou vide ».
3. Ajouter une réponse « animal inconnu », pour envoyer les nouvelles espèces à un humain.
4. Mettre le nouveau modèle dans le tableau de bord.
5. Essayer un poids différent par classe. Le modèle « photo entière » seul est meilleur sur l'impala (0,88 contre 0,85).
