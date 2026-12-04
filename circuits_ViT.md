# Circuits dans les ViT

## Travaux de base dans les LLM

Il faut avoir en tête les travaux sur le [flux résiduel](residual_stream.md) (au moins savoir ce que c'est)

Pour ces travaux , on se fonde sur la méthode **ACDC**  (Automatic Circuit DisCovery), introduite par Conmy et al. en 2023 dans l'article *Towards Automated Circuit Discovery for Mechanistic Interpretability*. Cet article travaillait dans les LLM.

### Principe de ACDC

L'idée de base est la suivante :

1. Représentation du modèle sous forme de graphe

ACDC modélise le Transformer comme un graphe orienté acyclique (DAG) :
- Les noeuds (Nodes) : Ce sont les composants atomiques du modèle : chaque tête d'attention (souvent décomposée en entrées Q, K, V et sortie) et chaque couche MLP.
- Les arêtes (Edges) : Elles représentent le flux résiduel qui relie la sortie d'un composant amont à l'entrée d'un composant aval.

2. L'algorithme d'élagage étape par étape

L'algorithme prend en entrée un jeu de données propres (clean), un jeu de données corrompues (corrupted), et un seuil de tolérance taux :

    1. Initialisation : On part du graphe complet (toutes les arêtes sont actives).
    2. Parcours à rebours (Tri topologique inversé) : On part des logits de sortie et on remonte couche par couche vers les embeddings d'entrée.
    3. Test de chaque arête entrant dans le nœud courant :
	    - On remplace temporairement le signal de cette arête par sa valeur issue de l'exécution corrompue (tout en maintenant les autres arêtes supprimées à leur état corrompu).
	    - On mesure l'écart entre la nouvelle sortie du modèle et la sortie propre originale (généralement via la divergence KL).
    4. Décision (Garder ou Couper) :
	    - Si l'écart est inférieur au seuil taux : l'arête n'a pas d'impact significatif sur la prédiction. On la supprime définitivement (elle restera figée sur l'activation corrompue).
	    - Si l'écart dépasse taux : l'arête est indispensable. On la conserve intacte et on passe aux nœuds qui l'alimentent.

### Exemple d'application

1. La tâche à effectuer (IOI : Indirect Object Identification)

Le modèle (GPT-2 Small) doit compléter une phrase contenant deux noms propres déjà mentionnés, en devinant lequel des deux reçoit l'action à la fin de la phrase.

2. Les données

- Phrase d'origine (Clean) :"When Mary and John went to the store, John gave a drink to"
- Prédiction attendue : " Mary" (probabilité élevée, car John donne à Mary, pas à lui-même).

- Phrase corrompue (Corrupted) :"When Alice and Bob went to the store, Charlie gave a drink to"

Prédiction du modèle sur cette phrase : Le modèle sait toujours qu'il faut prédire un prénom humain à la fin, mais comme Alice, Bob et Charlie ne forment plus un motif répété clair, la probabilité de prédire " Mary" s'effondre à quasi zéro.


2. Ce que ACDC isole grâce à cette paire

En injectant les activations de la phrase corrompue dans la phrase propre, ACDC élimine tout ce qui est commun aux deux phrases (la détection du mot "store", le fait que le mot suivant doit être un prénom humain, la conjugaison du verbe "gave").
Il ne conserve que les quelques dizaines d'arêtes (sur plus de 32 000 dans GPT-2) responsables du raisonnement logique :

1. Les têtes d'inhibition de nom (Name Mover & S-Inhibition Heads) : Repèrent que "John" est apparu deux fois et abaissent son score.
2. Les têtes de copie (Name Mover Heads) : Transfèrent l'autre prénom présent dans la phrase ("Mary") vers la position finale.

4. Un second exemple très connu : les années (Greater-Than)

Pour montrer comment la corruption s'adapte à la tâche, voici un autre exemple tiré du même article :
-  Tâche : Prédire une année de fin cohérente (supérieure à l'année de début).
- Texte d'origine : "The war lasted from the year 1732 to the year 17" → Le modèle prédit des nombres > 32 (ex. 33, 34, 45).
- Texte corrompu : "The war lasted from the year 1701 to the year 17" → Le modèle prédit n'importe quel nombre > 01 (ex. 02, 05, 15).
- Résultat : ACDC isole uniquement le petit circuit mathématique qui compare deux nombres à deux chiffres (32 vs 01).

## Adaptation aux ViT

Le problème dans les ViT, est que les données sont continues, pas des token séparés.

Le papier *Seeing Through Circuits* propose la solution suivante :

- tache : classification d'objet.
- données clean : une image (eg :contenant un zebre)
- données corrompues : la même image, segmentée puis dans laquelle le zèbre est supprimé par **In painting**

A noter : Il existe un risque que l'inpainting génère des artefacts qui perturbent la decouverte des circuits.

Si l'image corrompue contient des anomalies visuelles artificielles (par exemple, un carré gris net, du flou brusque ou des textures incohérentes générées par l'inpainting), le ViT va activer des circuits de détection d'anomalies ou de contours artificiels qui n'ont rien à voir avec l'objet étudié.
- Lors du patching, Vi-CD risquerait alors de sélectionner les arêtes qui réagissent à l'artefact plutôt que celles qui encodent réellement la classe de l'objet.

Outre la discussion gratuite qui signale que l'inpainting est une solution ad-hoc, les auteurs proposent une **Validation par la fidélité** (Faithfulness) et le **Steering** :

Pour prouver que les circuits découverts ne sont pas de simples artefacts liés à l'inpainting, les auteurs valident leurs résultats sur des images naturelles non modifiées (en vérifiant que le sous-graphe seul prédit correctement les vraies images) ainsi que sur des attaques typographiques (où l'image corrompue est une vraie photo avec du texte ajouté, sans aucun inpainting)

