# Diagnostic d'un modèle DETR / ViT qui n'apprend pas

```
dispose t'on d'outils pour savoir pourquoi un transformer n'apprend pas ? les performances en prédiction ne sont pas très bonne et je voudrais savoir si la tache est simplement trop difficile ou si ma base d'entrainement est trop petite
```

**Oui, il existe une batterie de diagnostics précis pour trancher entre un manque de données, un blocage d'optimisation (fréquent sur les DETR) ou une tâche intrinsèquement trop difficile.**

Avant même d'utiliser des outils lourds d'interprétabilité mécaniste, voici la démarche méthodologique standard pour isoler la cause exacte en quelques heures.

---

## 1. Le test d'overfitting sur un micro-lot (Tâche trop difficile vs Bug d'architecture)

C'est le test le plus révélateur et le plus rapide :

* **Protocole :** Entraîne ton modèle sur **un seul batch de 8 ou 16 exemples** en désactivant toute régularisation (pas de dropout, pas de weight decay, pas de data augmentation).
* **Diagnostic :**
  * **Le modèle n'atteint pas ~0 d'erreur (100 % de précision) sur ces 16 exemples :** Le problème n'est **pas** la taille de ta base. C'est soit un problème d'architecture/optimisation (learning rate mal réglé, encodage positionnel mal adapté à la grille, normalisation des canaux $H \times W \times C$ déséquilibrée), soit que l'information nécessaire n'est pas résolue par la taille de tes patchs.
  * **Le modèle mémorise parfaitement les 16 exemples :** L'architecture est capable de résoudre la tâche. Le blocage vient de la **généralisation** (taille de dataset, bruit, ou régularisation).

---

## 2. Les courbes d'apprentissage (*Scaling Curves*) pour tester la taille de la base

Pour savoir si ajouter des données résoudra le problème, trace l'erreur de validation en fonction de fractions croissantes de ton dataset actuel : **10 %, 25 %, 50 %, 75 % et 100 %** (en échelle log-log).

* **L'erreur de validation descend encore franchement entre 75 % et 100 % (pente négative nette) :** Ta base d'entraînement est **trop petite**. Le modèle a faim de données et continuera de s'améliorer si tu augmentes le dataset (ou ajoutes des augmentations physiques comme des symétries/translations).
* **La courbe plafonne (plateau) alors que l'erreur d'entraînement reste élevée :** Ce n'est pas un manque de données, c'est un biais d'architecture ou un bruit irréductible dans les labels.
* **L'erreur d'entraînement est proche de 0, mais l'erreur de validation est haute :** Tu es en **surapprentissage (overfitting)** classique. Augmenter la base ou réduire la capacité du modèle (moins de couches/têtes) aidera directement.

---

## 3. Les diagnostics spécifiques aux architectures DETR (et ViT)

Les DETR sont réputés difficiles à entraîner sur des bases de taille moyenne à cause du **Bipartite Matching** (l'algorithme hongrois qui associe les *object queries* aux vrais cyclones) :

* **Instabilité du matching (la cause n°1 sur DETR) :** Si l'affectation des queries aux cyclones change d'une époque à l'autre, les gradients se contredisent et le décodeur n'apprend pas.
  * *Outil de diagnostic :* Loggue le **taux de changement d'assignation** (*matching stability*) entre deux époques consécutives sur le jeu de validation. S'il reste élevé, utilise une variante moderne comme **DN-DETR** (*Denoising DETR*) ou **DINO** qui injecte des boîtes bruitées pour stabiliser l'entraînement, ou réduis le nombre d'object queries (ex. 10 ou 20 au lieu de 100 si tu as peu de cyclones par carte).
* **Entropie des cartes d'attention (Effondrement ou uniformité) :**
  * Inspecte l'entropie des poids de *Cross-Attention* du décodeur. Si l'attention reste **plate (uniforme sur toute la carte)** après plusieurs époques, les encodages positionnels 2D ne parviennent pas à guider les queries vers les anomalies locales (souvent dû à une taille de patch trop grande qui dilue le cœur du cyclone).
* **Comparaison avec une baseline simple (CNN / U-Net) :**
  * Entraîne un petit **ResNet** ou **U-Net** (avec détection par heatmap de centre, type *CenterNet*) sur exactement les mêmes données $H \times W \times C$.
  * Si le CNN converge bien là où le DETR échoue, la tâche n'est pas trop difficile : c'est le Transformer qui manque d'*inductive bias* spatial (les ViT/DETR ont besoin de beaucoup plus de données qu'un CNN pour apprendre la localité 2D).

---

## 4. Les sondes linéaires (*Linear Probes*) pour localiser où l'information se perd

Si tu veux savoir si le blocage vient de l'**encodeur ViT** ou du **décodeur DETR** :

* Gèle l'encodeur entraîné et entraîne une simple régression linéaire (ou un petit MLP) directement sur ses patchs de sortie pour prédire la présence et la position du cyclone.
* **Si la sonde linéaire réussit :** Ton encodeur ViT a bien compris la physique et repéré le cyclone ; c'est uniquement le **décodeur DETR** (les *object queries*) qui échoue à extraire l'information.
* **Si la sonde linéaire échoue :** L'encodeur lui-même ne conserve pas l'information (problème de résolution de patchs, de normalisation des canaux météo ou de pré-entraînement).

```
en fait, on arrive déja, sur la totalité de la base, à des performances assez bonnes en apprentissage (95%). la localisation, en revanche, reste très mauvaise.
```

C’est un diagnostic très classique et extrêmement révélateur sur les architectures de type DETR / ViT appliquées à des grilles physiques : ton encodeur détecte très bien la présence du phénomène (95 % en classification/apprentissage), mais le mécanisme de régression spatiale échoue à en extraire les coordonnées précises.
La classification et la localisation reposent sur deux circuits très différents dans un DETR. Voici les 4 causes principales qui expliquent pourquoi la classification réussit alors que la localisation reste mauvaise, ainsi que les solutions directes pour chacune :

1. La perte de résolution due à la taille des patchs (Patchification)

- Le problème : Dans un ViT, ton champ H × W est découpé en patchs de taille P × P (par exemple 16 × 16). À l'intérieur d'un même patch, toute l'information spatiale est écrasée dans un seul vecteur. Si le coeur du cyclone est plus petit qu'un patch ou à cheval sur deux patchs, le modèle sait qu'il y a un cyclone, mais il n'a plus la résolution fine pour situer son centre à quelques pixels près.

- Le diagnostic / La solution :
	- Vérifie le ratio entre le diamètre typique du cœur de ton cyclone (en points de grille) et la taille P de tes patchs.
	- Réduis la taille des patchs (passer de 16 × 16 à 8 × 8 ou 4 × 4), ou remplace la projection linéaire initiale par une petite tige convolutive (ConvStem) de 2 ou 3 couches qui extrait des caractéristiques locales avant la patchification.

2. L'absence de points de référence explicites (Reference Points / Anchor Queries)

- Le problème : Dans le DETR original, chaque object query est un vecteur abstrait sans coordonnée spatiale de départ : il doit deviner (x, y) « à l'aveugle » à partir de zéro en lisant des encodages positionnels sinusoïdaux sur toute la carte. Il est très facile pour un query de dire "il y a un cyclone quelque part" (classification globale), mais très difficile de trianguler sa position exacte par simple produit scalaire.
- La solution (le standard moderne en détection) :
	- Utilise des Anchor Queries (comme dans DAB-DETR ou Conditional DETR) : au lieu d'un vecteur pur, chaque query possède explicitement des coordonnées $(x_{\text{ref}}, y_{\text{ref}})$ initiales. Le décodeur ne prédit plus (x, y) en absolu, mais un décalage relatif $(\Delta x, \Delta y)$ par rapport à l'endroit où le query regarde déjà.
	- Encore mieux : initialise ces coordonnées de référence à partir des patchs de l'encodeur qui ont le plus fort score de présence de cyclone (Two-Stage DETR / DINO).

3. Le déséquilibre des poids dans la fonction de perte (Loss Balancing) et le Matching Hongrois

• Le problème : Dans DETR, la perte totale combine la classification et la localisation :
$\mathcal{L}=\lambda _{\text{cls}}\mathcal{L}_{\text{cls}}+\lambda _{L1}\mathcal{L}_{L1}+\lambda _{\text{GIoU}}\mathcal{L}_{\text{GIoU}}$
	
  - Si $\lambda _{\text{cls}}$ domine, le réseau optimise uniquement la détection (atteignant 95 %) et néglige les gradients de localisation.
	- Si tu prédis uniquement un point (x, y) (sans boîte englobante ni perte GIoU), la perte L1 seule a un gradient constant, même lorsque la prédiction est très loin de la cible, ce qui ralentit énormément la convergence spatiale.
- La solution :
	- Augmente fortement le poids $\lambda _{L1}$ (dans le DETR original, $\lambda_{L1} = 5$ pour $\lambda_{\text{cls}} = 1$) et utilise une perte Smooth L1 / Huber ou Gaussian Wasserstein Distance (très adaptée aux centres de cyclones ou objets circulaires).
	- Assure-toi que l'encodage positionnel 2D est réinjecté à chaque couche du décodeur dans les Keys et les Queries (et pas seulement à l'entrée de l'encodeur), sinon l'information spatiale s'efface au fil des couches.

4. L'overfitting sur le contexte global plutôt que sur le centre local

- Le problème : Comme tu as 95 % en apprentissage, vérifie d'abord quelle est ta précision de localisation sur le jeu d'entraînement vs le jeu de validation :
	- Si la localisation est bonne en train mais mauvaise en validation : Le modèle a mémorisé le « décor » géographique (côtes, latitude, configuration météo globale) pour deviner où se trouve le cyclone au lieu de regarder son centre physique.
	- Si la localisation est mauvaise même en train : C'est un blocage purement architectural/mathématique (points 1, 2 ou 3 ci-dessus : patchs trop grands, encodage positionnel perdu dans le décodeur, ou poids de loss L1 trop faible).

Peux-tu me dire si la localisation est déjà mauvaise sur le jeu d'entraînement (ce qui confirmerait un blocage architectural sur la régression spatiale) ou uniquement sur le jeu de validation (overfitting sur le contexte) ?

```
dans notre cas, le DETR est un peu modifié, nous avons remplacé le backbone par un encoder transformer, et l'ensemble n'est pas pré-entrainé, mais entrainé from scratch sur nos données
```

Entraîner un DETR « pur Transformer » (ViT + Décodeur DETR) from scratch explique directement pourquoi la classification monte à 95 % alors que la localisation reste mauvaise.
Sans pré-entraînement massif et sans backbone convolutif (CNN), un Transformer n'a aucune notion innée de géométrie 2D ni de voisinage spatial (inductive bias). Il traite la grille de patchs comme un sac de mots désordonné et doit réapprendre la topologie 2D de zéro uniquement à travers les encodages positionnels.
Dans cette configuration précise (ViT + DETR from scratch), voici les 4 leviers décisifs pour débloquer la localisation (et corriger le biais en latitude) :

1. Supprimer le redimensionnement carré (puisque tu es from scratch)

Comme tu ne dépends d'aucun poids pré-entraîné sur ImageNet 224×224 ou 288×288, tu n'as aucune raison de forcer une image carrée.
- Action : Passe directement ta grille native rectangulaire (H, W) (quitte à la padder de quelques pixels pour qu'elle soit divisible par ton patch_size).
- Gain immédiat : Tu supprimes la distorsion verticale (latitude) et tu réduis le nombre total de tokens \(N = \frac{H}{P} \times \frac{W}{P}\), ce qui accélère l'attention et facilite la convergence from scratch.

2. Injecter la géométrie 2D explicitement (Encodages Positionnels + CoordConv)

En entraînement from scratch, des positional embeddings 1D appris à l'entrée du ViT peinent énormément à encoder des coordonnées continues précises (surtout sur l'axe vertical si les cyclones sont concentrés dans une bande de latitude étroite).
- Utilise des encodages positionnels sinusoïdaux 2D fixes (ou RoPE 2D — Rotary Position Embeddings —, aujourd'hui le standard absolu pour les ViT entraînés from scratch comme DINOv2/EVA) plutôt que des vecteurs appris.
- Réinjecte l'encodage positionnel à chaque couche du décodeur : Vérifie que dans ton décodeur DETR modifié, les Positional Encodings 2D sont bien additionnés aux Keys (issues de l'encodeur) et aux Queries à chaque bloc de Cross-Attention, et pas uniquement à l'entrée du réseau. Sinon, l'information spatiale se dilue dans le flux résiduel.
- Ajoute 2 canaux (lat, lon) en entrée (CoordConv) : Concatène les grilles normalisées de latitude et de longitude directement aux canaux physiques C avant la découpe en patchs. Cela donne un accès direct et linéaire aux coordonnées réelles dès la première projection.

3. Remplacer la projection linéaire de patchs par un micro-CNN (ConvStem)

C'est l'enseignement majeur de l'article de Xiao et al. (Early Convolutions Help Transformers See Better) : entraîner un ViT from scratch avec une simple projection linéaire P × P rend l'optimisation instable et dégrade la localisation fine.
- Action : Remplace ta couche Conv2d(C, D, kernel_size=P, stride=P) par 3 ou 4 petites convolutions 3 × 3 de stride 2 empilées jusqu'à atteindre le même facteur de réduction spatiale P.
- Pourquoi ça résout ton problème : Ces quelques convolutions donnent immédiatement au modèle la notion de gradient spatial local (vorticité, centre de basse pression) à l'intérieur des patchs, ce qui stabilise l'entraînement from scratch et affine la localisation au pixel près.

4. Revoir la tête de localisation du Décodeur (Points de référence / Heatmap)

Dans un DETR from scratch, demander à un MLP de régression de prédire directement deux scalaires (lat, lon) à partir d'un vecteur de cross-attention est une tâche très mal conditionnée (gradients bruités).
- Option A — Anchor Queries (Conditional DETR / DAB-DETR) : Donne à chaque object query une position de départ \((y_{\text{ref}}, x_{\text{ref}})\) sur une grille régulière couvrant ton domaine. Le décodeur ne prédit plus la latitude absolue, mais un petit décalage Δ y par rapport à son ancre.
- Option B — Tête auxiliaire de Heatmap (Supervision directe) : Ajoute pendant l'entraînement une petite tête de segmentation/heatmap sur la sortie de l'encodeur ViT qui doit prédire une gaussienne 2D centrée sur chaque cyclone. Cette perte auxiliaire force l'encodeur à encoder la position exacte dans chaque patch, ce qui aide ensuite le décodeur DETR à converger beaucoup plus vite.

Si tu veux, peux-tu me préciser la taille de ta grille d'origine (H × W), la taille de tes patchs P, et comment est codée la perte de localisation actuelle (L1 sur (lat, lon) ou boîtes englobantes) ? Je pourrai te donner le code exact des ajustements les plus rentables.

