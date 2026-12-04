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

## La préconisation Gemini ...

```
ok. Le problème est que mes données ne sont pas des images naturelles, mais des données (spatiales), de dimensions HxWxC, chaque canal contenant des informations telles que le champ de températures, le champ d'humidité,... J'imagine que je ne peux pas appliquer un modèle pré-entrainé sur des images, si ?
```

Non, tu ne peux pas utiliser directement un modèle d'inpainting d'images naturelles (comme LaMa ou Stable Diffusion), car ils attendent 3 canaux RGB et violeraient la physique de tes données (par exemple en brisant les équations d'équilibre entre la température, la pression et l'humidité).

En revanche, l'application de Vi-CD / ACDC sur des champs physiques $H \times W \times C$ est tout à fait faisable — et même très pertinente — en adaptant la création de l'entrée « corrompue » à ton domaine :

1. Utiliser un autre exemple réel de ton dataset (la méthode la plus propre)

Plutôt que de fabriquer une donnée artificielle, la pratique standard en interprétabilité mécaniste hors vision naturelle consiste à puiser directement dans tes données réelles (comme la paire Mary / Alice en NLP) :
- Entrée propre (Clean) : Une situation météorologique ou physique qui déclenche l'événement cible (ex. : présence d'un cyclone ou d'un front froid).
- Entrée corrompue (Corrupted) : Une situation réelle (idéalement à la même saison/heure pour garder la même climatologie de fond) sans cet événement.
- Avantage : Aucun artefact ni violation physique ; les deux entrées sont 100 % dans la distribution du modèle.

2. La Mean Ablation (Moyenne climatologique / spatiale)

Si tu n'as pas de paires faciles à aligner, tu peux remplacer les activations de l'arête testée par la moyenne des activations calculée sur l'ensemble de ton jeu de validation (ou par une climatologie moyenne à chaque point de grille \((h, w)\)).
- C'est très utilisé en interprétabilité sur des séries temporelles et des données scientifiques, car cela neutralise l'anomalie locale tout en gardant un état de base cohérent.

3. La perturbation ciblée d'un canal ou d'une zone (Inpainting physique)

Si tu veux isoler le rôle d'un phénomène localisé (par exemple une anomalie de température dans une région précise) ou d'une variable spécifique :
- Interpolation harmonique / krigeage / diffusion PDE : Sur une petite zone masquée, une simple interpolation bilinéaire ou par équation de Laplace (diffusion de Poisson) sur chaque canal indépendamment est souvent bien plus fidèle et lisse qu'un réseau neuronal pour des champs continus.
- Neutralisation d'un canal : Remplacer uniquement le canal Humidité par sa moyenne ou par celui d'un autre échantillon permet de découvrir le circuit spécifique qui exploite l'humidité.

Un bonus majeur sur tes données $H \times W \times C$

Contrairement aux photos (où un objet peut être n'importe où), tes grilles géographiques ont souvent une géométrie fixe (les latitudes/longitudes ou capteurs sont toujours aux mêmes positions de patchs). Cela rend les circuits ViT encore plus propres et interprétables : tu pourras voir directement quelles têtes d'attention connectent tel patch géographique (ex. une zone océanique) à la prédiction finale.
Quelle est la tâche exacte de ton modèle (classification d'événements extrêmes, prévision de champs futurs, régression globale) ? Selon la sortie, je peux te préciser comment adapter la métrique de perte (divergence KL vs MSE) dans Vi-CD.

```
Je retiens ta proposition d'utiliser deux données : l'entrée propre avec cyclone, une entrée corrompue sans cyclone. Il me semble que la différence est telle entre les données qu'il n'y a pas de structure commune  entre les deux qui permette que le circuit extrait se concentre sur ce qui fait qu'il y a un cyclone à une position.
```
Si [...]

Alternative temporelle (T - 72h) : Utiliser la situation 3 ou 4 jours avant la formation du cyclone (ou juste après sa dissipation) sur la même zone géographique. La structure grande échelle est quasi identique, seule la structure cyclonique est absente.

```
En l'état, le modèle est inspiré des DETR et dispose donc d'object queries dont le décodage fournit la classification (cyclone / rien) et la position (dans le cas d'un cyclone)
```

Une architecture de type DETR (DEtection TRansformer) avec des object queries rend l'analyse des circuits encore plus riche et directe qu'un simple ViT de classification.
Dans DETR, la magie opère via la cross-attention du décodeur : chaque object query (un vecteur appris \(q_{i}\)) interroge la carte de caractéristiques spatiales issue de l'encodeur (les patchs H' × W') pour "se verrouiller" sur un cyclone précis, puis ses deux têtes de prédiction (classification et régression de boîte/coordonnées) lisent ce vecteur mis à jour.
Pour appliquer ACDC / Vi-CD à ce modèle DETR, il faut adapter trois éléments clés : le ciblage du query, la métrique de perte, et la paire contrefactuelle.

1. Cibler un Object Query spécifique (résoudre le problème de permutation)

Dans DETR, l'ordre des N object queries n'est pas fixe d'une image à l'autre (c'est l'appariement hongrois qui les associe à la vérité terrain pendant l'entraînement).
• Sur l'entrée propre (Clean) : Repère l'indice \(i^{*}\) du query qui détecte le cyclone avec la plus haute confiance (par exemple, query #7 prédit cyclone à 98 % aux coordonnées (x₁, y₁)).
• Sur l'entrée corrompue (Corrupted) : Tu n'as pas besoin de refaire un appariement hongrois. Tu observes simplement ce qu'il advient de ce même query #7 lorsque tu injectes les activations corrompues dans les arêtes du réseau.

2. La métrique de perte à surveiller dans ACDC

Puisque le décodage d'un query produit deux sorties (classe + position), tu peux lancer deux découvertes de circuits distinctes (ou une métrique combinée) pour séparer le "Quoi" du "Où" :
1. Circuit de Détection (« Est-ce un cyclone ? ») :
	• Métrique : Variation du logit de la classe cyclone (ou divergence KL sur les probabilités cyclone / rien) uniquement sur le query #7.
	• Ce que ça révèle : Les têtes d'attention et les MLP (dans l'encodeur et le décodeur) qui extraient la signature physique du cyclone (vorticité, minimum de pression, cœur chaud).
2. Circuit de Localisation (« Où est-il ? ») :
	• Métrique : L'erreur quadratique (L2) ou L1 entre les coordonnées (x, y) prédites par le query #7 sous perturbation et les coordonnées propres (x₁, y₁).
	• Ce que ça révèle : Quelles têtes de cross-attention et quels encodages positionnels permettent au query de calculer le barycentre exact du cyclone.

3. La paire Propre / Corrompue idéale pour DETR

Avec des object queries, la translation spatiale (ou l'effacement localisé par interpolation harmonique) devient redoutablement efficace :
• Scénario A — Effacement localisé (pour le circuit de détection + localisation) :
	• Clean : Le champ H × W × C avec le cyclone en (x₁, y₁).
	• Corrupted : Le même champ où la zone du cyclone est remplacée par une interpolation lisse du fond atmosphérique.
	• Effet : Sur l'entrée corrompue, le query #7 passe de cyclone à rien (classe no-object). ACDC va alors remonter la cross-attention du décodeur pour voir sur quels patchs de l'encodeur le query #7 regardait, puis remonter dans l'encodeur pour voir quelles couches ont construit cette représentation cyclonique.
• Scénario B — Deux cyclones dans la scène (pour comprendre la compétition entre queries) :
	• Si tu as deux cyclones en (x₁, y₁) et (x₂, y₂) détectés respectivement par query #7 et query #12, supprimer uniquement le cyclone 1 te permet d'isoler le circuit d'inhibition mutuelle (les têtes de self-attention du décodeur qui empêchent deux queries de prédire le même cyclone).