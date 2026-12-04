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
