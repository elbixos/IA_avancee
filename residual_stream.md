<script>
MathJax = {
  tex: {
    inlineMath: {'[+]': [['$', '$']]}
  }
};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@4/tex-chtml.js"></script>

# Residual Stream

## Présentation du concept

A peu près tout vient de ceci : [https://transformer-circuits.pub/2021/framework/index.html](https://transformer-circuits.pub/2021/framework/index.html).
Je ne compile tout ceci ici que pour mieux le comprendre.

L'objectif est de mieux comprendre le fonctionnement des transformers. Pour cela, les auteurs ont pris des exemples simplifiés de réseaux, et observé leur comportement.

Ils en ont tiré un paradigme pour le fonctionnement des réseaux,
le **flux résiduel**.

Ce flux résiduel est le flux de données dans un transformer, si l'on fait, pour le moment, abstraction des opérations au sein des têtes d'attentions, et au sein des MLP. Il ne s'y passe aucune opération, et les auteurs le voient comme un moyen de communication entre les différentes composantes du réseau.

On peut en voir une représentation ci-dessous (image tirée de la source précédente)

![Le flux résiduel](Images\residual_stream1.png)

Les têtes d'attentions, comme le MLP, "lisent" leurs données d'entrée depuis le flux résiduel. Ils "écrivent" leurs sorties dans ce flux résiduel.

Le point important pour la suite, est que la "lecture" comme l' "écriture" sont effectuées par des opérations matricielles, donc des projections linéaires.

*Dans le cas des têtes d'attention, on le verra plus loin. Dans le cas du MLP, c'est le cas par design du MLP qui empile : Une couche linéaire / Une non linéarité / Une couche linéaire*

Ceci induit :

- que les composants d'un bloc peuvent **sélectionner des informations** en entrée si celles ci sont dans des sous-espaces spécifiques de l'espace d'embedding du flux résiduel.
- que les **informations en sortie d'un bloc peuvent être rangées** dans des sous espaces spécifiques de l'espace d'embedding du flux résiduel.

Selon les auteurs, ce flux résiduel a une structure profondément linéaire car les couches lisent avec une projection linéaire et re-projettent leurs sorties avec une projection linéaire.

## Le flux résiduel comme moyen de communication entre couches

Globalement, on voit aisément dans le schéma de la section précèdente qu'une couche donne des informations à la couche suivante. Le schéma ci-dessous (partie gauche) montre plus précisément comment ceci est effectué :

![poids virtuels](Images\virtual_weights1.png)

Quelques notations : Disons que dans une couche (pour le moment, non indicée),
- le flux résiduel entrant est $x _{in}$.
- on note $in$ l'entrée lue par $W_I$. On a $in = W_I~.~x _{in}$
- on note $out$ la sortie de la couche.
- notons $L$ l'action de la couche. On a $out = L(in)$ 
- on note $r$ la sortie après projection par $W_O$, avant ré-injection dans le flux. On a $r = W_O~.~out$
- le flux résiduel sortant est $x _{out}$

On a donc 

$$ x _{out} = x _{in} + r = x _{in} + W_O~.~out = x _{in} + W_O~.~L(in)$$

ou encore

$$ x _{out} = x _{in} + W_O~.~L(W_I~.~x_{in}) $$

Mais ce qui nous intéresse est plus simple : c'est le flux résiduel sortant de la couche en fonction de la sortie de la couche avant re projection :

$ x _{out} = x _{in} + r = x _{in} + W_O~.~out$

Si l'on s'intéresse à l'action de la couche 2, et que l'on indice maintenant le numéro de couche.

l'entrée lue dans le flux résiduel par la couche 2 est : $in^2 = W_I ^2 ~.~ x _{in} ^2$.

Or $x _{in} ^2 = x _{out}^1 = x _{in} ^1 + W_O ^1 ~.~out$

On a donc : 
$$in^2 = W_I ^2 ~.~ (x _{in} ^1 + W_O ^1 ~.~out)$$

Si l'on développe, on obtient :

$$in^2 = W_I ^2 ~.~ x _{in} ^1 + W_I ^2 ~.~ W_O ^1 ~.~out$$

On voit que le calcul matriciel $W_I ^2 ~.~ W_O ^1$ permet de lire
les informations en sortie de la couche 1, et de les injecter dans la couche 2.

**Remarque** : *Pour ce qui précède, peu importe que l'opération $L$ faite dans une couche soit linéaire ou non.*

De l'équation précédente, les auteurs proposent la notion de **poids virtuels**, qui sont présentés dans la partie droite de la figure précédente.

On a vu que ces **poids virtuels** connectent la sortie de la couche 1 à l'entrée de la couche 2. Ces poids sont réunis dansd une matrice, virtuelle, car jamais réellement calculée, mais qui s'écrirait $W_I ^2 ~.~ W_O ^1$.

Par récurrence, on a exactement le même principe **entre une couche et toute couche ultérieure**.

Les auteurs ajoutent, comme précisé dans la présentation générale du concept, que si les couches utilisent des sous espaces différents de l'espace d'embedding du flux résiduel, une couche peut envoyer **différentes informations** à **différentes couches ultérieures**.

Ceci est précisé ci-dessous :

![communication via sub space ](Images/subspace_communication.png)


## Action des têtes d'attention

Ce qui nous intéresse ici est de voir ce que font les têtes d'attention de ce flux résiduel, en particulier **entre les tokens** de ce flux résiduel.

### A retenir des démonstrations qui suivront

Un premier point important à avoir en tête est que le flux résiduel
$x$ concerne la totalité de la séquence. Chaque token est une partie de ce flux et possède son propre flux résiduel (une position dans la séquence)

Revoyons la structure de ce flux résiduel, identique à celle de la séquence d'origine :

![exemple de flux](Images/sequence_initiale.png)

La conclusion des auteurs pour cette section est qu'une tête d'attention **déplace le flux résiduel d'un token vers le flux résiduel d'un autre**, comme illustré dans la figure ci-dessous.

![déplacement de l'information entre tokens](Images/attention_move_information.png)

Mais une autre considération va être démontrée :
la **sélection des tokens** dont on tire de l'information pour enrichir un token destination est complètement séparable de **l'information retirée** du token source et de **sa ré-injection** dans le token destination.

De ceci, on tire la derniere conclusion importante :
Il est possible pour une tête d'attention, de *cacher de l'information* de certains tokens dans le flux résiduel d'autres tokens pour utilisation ultérieure. **L'encodage d'un token n'a pas forcément vocation à enrichir ce token en particulier**

### Démonstration

Pour la démonstration, gardons en mémoire les faits suivant (bien avoir en tête la structure du flux, illustrée au dessus)

- une multiplication de la séquence par la gauche (exemple : $x.M$) mixe les informations de chaque token en parallèle. On travaille "par token"
- une multiplication par la droite ($exemple : M'.x$) mixe ensemble chaque position de l'ensemble des tokens. On travaille "par position".

Ceci fait, on reprend l'expression de l'attention :

$ h = A~.~x~.~V_0 = A~.~x~.~W_V~.~W_O$

*Remarque :* $W_O$ et $W_V$ *correspondent à une transposition près à $V_{up}$ et $V_{down}$ évoqués dans la partie* [mécanismes d'attention](mecanisme_attention.md)

Compte tenu de l'explication précédente sur le travail des matrices :

- $W_O$ et $W_V$ travaillent "par token"
- $A$ travaille "par position"

De ce fait, on peut considérer l'action d'une tête d'attention comme suit :

1. on calcule les *value* de chaque token $v = x~.~W_V ^T $. Ceci sélectionne quelle information est lue par token 
2. $r = A~.~x~.~W_V = A~.~v$ combine les vecteurs $v_j$ précedemment obtenus pour donner le *resultat* 
3. $h = A~.~x~.~W_V~.~W_O = r~.~W_O ^T$ calcule la *sortie* associée à chaque token.

**Notons que ceci montre bien l'existence des matrice de lecture / ecriture dans le flux !** $W_V$ est ainsi la matrice de lecture, $W_O$ la matrice de projection.
En effet, pour un token $x_i$, sa value est calculée par $v_i = M_V~.~x_i$ (idem pour l'action de $W_O$) 

Cette double action, "par token" et "par position" transforme
une matrice $[n _{seq}, dim]$ (la séquence) en une autre matrice $[n _{seq}, dim]$ (la sortie de la tête d'attention).

Cela semble être bien décrit en utilisant des produits tensoriels.
Je ne suis pas trop familier de ces notations, mais voici une idée de ce qu'il faut en tirer :

$M \otimes R$ représente une opération $M$ **par position** et une opération $R$ **par token**.
Plus rigoureusement :

$$(M \otimes R).x~=~ M~.~x~.~R^T$$

Ainsi,

- le calcul des *value* peut être écrit comme $(Id \otimes W_V).x$
- le calcul des *resultats* peut être écrit comme $(A \otimes Id).x$
- le calcul des *sorties* peut être écrit comme $(Id \otimes W_O).x$

Et le calcul global de la tête d'attention comme :

$$ (Id \otimes W_O) ~.~ (A \otimes Id) ~.~ (Id \otimes W_V) ~.~ x$$

Ce qui, se factorise : $(Id.A.Id \otimes W_O.Id.W_V) ~.~x$, soit au final :

$h = (A \otimes W_O.W_V)~.~x$

On voit dans cette écriture que $A$ travaille de façon séparée de $W_O.W_V$.

*je ne sais pas vraiment ce qu'on a démontré ici. Car cette équation, selon la définition que j'ai donné de $\otimes$, pouvait être écrite directement à partir de la formule des têtes d'attention. Il s'agissait peut être de montrer que la tête d'attention agit comme un produit tensoriel, ou de faciliter certains calculs ultérieurs...*

- $A$ selectionne quels tokens sont importants pour d'autres
- $W_O ~.~ W_V$ définit quelle information est lue dans un token et en comment elle est réinjectée.

Il suit alors une petite démonstration sur un produit de 2 tetes d'attentions (si l'on enchainait 2 tetes d'attention sans MLP) qui génère des **Virtual Attention heads**, un peu dans la lignée des **Virtual Weigths** présentés dans la section précédente.
Je ne la détaille pas, je ne sais pas encore à quoi ca sert.

Regardons en vitesse ce qui se passe pour l'attention :

$$ A = softmax(q^T~.~k) = softmax( x^T~.~W_Q ^T~.~W_K~.~x)$$

Les matrices $W_K ^T$ et $W_K$ opèrent toujours ensemble
dans un calcul $W_K ^T~.~W_K$ pour définir la matrice d'attention.

Pour simplifier l'écriture d'équations ultérieures, les auteurs notent :

- $W_{QK} = W_K ^T~.~W_K$
- $W_{OV} = W_O ~.~W_V$

Notons que seul le calcul de $A$ est non linéaire dans la tête d'attention. Si l'on fixe $A$, l'action de la tête est pleinement linéaire. Si l'on ne fixe pas $A$, les actions "par token" restent linéaires.

## Path expansion trick

Pour comprendre ce qui se passe dans les transformers,
les auteurs vont **décomposer** le calcul des **couches successives**
en un calcul de différents termes qui correspondent tous à des **actions directes** des **entrées vers la sortie** du transformer.

Pour cela, ils prennent dans un premier temps l'exemple d'un transformer *Attention Only* à une couche, tel que présenté ci-dessous.

![transformer attention only mono couche](Images/transformer_une_couche.png)

En utilisant la notation tensorielle, on voit rapidement que l'action du transformer sur l'ensemble des token peut être noté
comme suit :

Comme ce calcul est un peu retord, pour le comprendre, je vais d'abord l'effectuer dans le cas où il n'y aurait qu'une tête d'attention :

$$T = Id\otimes W_U ~.~ (Id+ A ~\otimes~ W _{OV} ) ~.~ Id\otimes W_E$$

que l'on peut développer en :

$$T = Id\otimes W_U ~.~ W_E + A ~\otimes~ W_U ~.~ W _{OV} ~.~ W_E$$

On a bien l'addition de **deux actions** agissant **de bout en bout** et qui peuvent être analysées séparément.

reprenons ce calcul avec toutes les têtes :

$$T = Id\otimes W_U ~.~ (Id+ \sum_h A^h ~\otimes~ W_OV ^h) ~.~ Id\otimes W_E$$

On peut alors développer ce produit :

$$T = Id\otimes W_U ~.~ W_E + \sum_h A^h ~\otimes~ W_U~.~W_OV ^h~.~W_E$$

Dans cette équation pour chaque tête:

- $A^h$ décrit l'attention entre un **token en entrée** et un **logit en sortie**, c'est a dire à quels token on doit faire attention. 
- $W_U~.~W_OV ^h~.~W_E$ décrit comment chaque **token** modifie les **logits en sortie**, si ces derniers y prêtent attention.

C'est ce qui va nous permettre de définir les **circuits**
*Query-Key* et *Output-Value*

## Circuits Query-Key et Output Value

Pour chaque tête d'attention, on a un terme 
$A^h ~\otimes~ W_U~.~W_OV ^h ~.~W_E$, avec
$A^h = softmax (t^T~.~W_E ^T ~.~ W^h _{QK} ~.~ W_E ~.~t)$

**Important** : Il faut noter que ces opérations agissent en utilisant deux matrices de taille $[n _{vocab}, n _{vocab}]$. Un **token** est ici compris comme un numéro de token $\in [1,..., n _{vocab}]$, encodé en one hot vector. Ce vecteur a bien comme dimension $n _{vocab}$.

Nous avons ainsi 2 matrices (virtuelles):

- $W_E ^T ~.~ W^h _{QK} ~.~ W_E$ : Elle permet le calcul de la matrice d'attention, qui définit à quel point un **token** (destination) veut faire attention à un autre **token** (source). Elle constitue le **circuit Query-Key** (circuit QK). 
- $W_U~.~W_OV ^h ~.~W_E$ : Elle décrit comment un **token** modifie les **logits** de sortie si on prête attention à ce token.

## Les skip trigrams

### Définition et objectifs

Un skip trigram prend la forme suivante :

$A .. B \rightarrow C$

Cela signifie que : lorsque le token courant est **B**, le réseau cherche si le token **A** est quelque part avant (circuit QV). Le circuit OV implique alors que la présence de **A** pousse la prédiction du prochain token à être **C**.

Par exemple, on pourrait avoir comme skip trigram

$$chat ... est \rightarrow calin$$

Les auteurs prétendent qu'un transfomer (one layer, attention only) s'appuie exclusivement sur ces skip trigrams (et des bigrams). D'[autres auteurs](https://www.lesswrong.com/posts/b5HNYh9ne5vEkX5ag/one-layer-transformers-aren-t-equivalent-to-a-set-of-skip) contestent cette interprétation, tout en reconnaissant que ces trigrams ont une grande importance dans le fonctionnement des transformers.

### Extraction des Skip Trigrams

Pour comprendre comment extraire ces skip trigrams, renommons tout d'abord nos deux matrices des circuits QK et OV comme suit :

- $M _{QK} = W_E ^T ~.~ W^h _{QK} ~.~ W_E$
- $M _{OV} = W_U~.~W_OV ^h ~.~W_E$

En observant les matrices $M _{QK}$ et $M _{OV}$, on peut déduire des modes de fonctionnement du transformer à une couche.

Par exemple, On va chercher dans la matrice
$M _{QK}$ les plus forts coefficients.

On trouve ainsi que le token *est* fait particulièrement attention à la présence d'un token *chat*.

Puis la matrice OV montre que le token "chat" booste la sortie "calin".

la conjugaison des actions de ces deux matrices forme le skip trigram "chat ... est -> calin"

Un point que je ne comprenais pas est le **skip trigram de copie**, qui semble très courant.

par exemple : **"perfect ... are -> perfect"**.

C'est juste dû aux textes qui réutilisent très souvent des mots précédents. Par exemple

"The conditions are perfect, the lights are perfect..."
ou
"Things that seem perfect are perfect only on the surface."

Ce skip trigram signale juste que si certains adjectifs précèdent "est", on booste leur probabilité de ressortir.


## Transformer à 2 couches :

les équations précédentes tiennent en partie, avec une petite modification

$$T = Id \otimes W_U . ( Id + \sum _{h \in H_2} A^h \otimes W _{OV} ^h ) . ( Id + \sum _{h \in H_1} A^h \otimes W _{OV} ^h ) . Id \otimes W_E$$

$$T = Id \otimes W_U . W_E  + \sum _{h \in H_1 \cup H_2} A^h \otimes ( W_U . W _{OV}^h . W_E ) + \sum _{h_2 \in H_2} \sum _{h_1 \in H_1} ( A ^{h_2} A ^{h_1} ) \otimes ( W_U . W _{OV} ^{h_2} W _{OV} ^{h_1} . W_E )$$

Dans cette derniere équation, les deux premiers termes sont connus (section précédente). Le troisième terme montre l'action de la combinaison des deux tetes.

revoici ce terme :

$$A ^{h_2} A ^{h_1} \otimes ( W_U . W _{OV} ^{h_2} W _{OV} ^{h_1} . W_E )$$

Il faut que je relise tout ca calmement, mais il semble que voila ce que cela implique :

### Les têtes d'induction

Cela permet au réseau de créer une **tete d'induction**.

Celle ci permet de completer des motifs de type
"A B ... A -> B" comme dans "[my cat] is Felix [, the culprit] is -> Felix"

Ceci, meme si aucun trigram ne porte spécifiquement sur Felix !

Étape 1 : La tête de la couche 1 copie le token précédent

- Rôle : C'est une Previous Token Head (tête du token précédent).
- Action : À chaque position, elle regarde simplement le mot juste avant elle (grâce aux encodages positionnels).
- Résultat : Au niveau du mot "Félix", le flux résiduel reçoit une copie de l'information "le mot juste avant moi était 'appelle'".

Étape 2 : La tête de la couche 2 fait le lien

- Rôle : C'est la tête d'induction proprement dite.
- Action (Circuit QK) : Le mot actuel est "appelle". La tête $h_{2}$ ne cherche pas un autre mot "appelle" dans le passé ; elle cherche un mot dont le flux résiduel contient l'étiquette "précédé de 'appelle'" (écrite par $h_{1}$ à l'étape 1). Elle tombe donc pile sur "Félix".
- Action (Circuit OV) : Une fois verrouillée sur "Félix", la matrice $W_{OV}^{h_{2}}$ recopie simplement ce mot vers la sortie.

Nice !
next : comment les MLP modifient ce tableau dans un vrai LLM ?

ou Qu'est ce que ca donne dans les ViT ?

Articles de référence :
- Seeing Through Circuits: Faithful Mechanistic Interpretability for Vision Transformers (Żukowska et al., 2026)
- Interpreting CLIP's Image Representation via Text-Based Decomposition (Gandelsman et al., 2024).
