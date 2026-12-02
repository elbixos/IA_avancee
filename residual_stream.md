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

1. on calcule les *value* de chaque token $v = x~.~W_V $. Ceci sélectionne quelle information est lue par token 
2. $r = A~.~x~.~W_V = A~.~v$ combine les vecteurs $v_j$ précedemment obtenus pour donner le *resultat* 
3. $h = A~.~x~.~W_V~.~W_O = r~.~W_O$ calcule la *sortie* associée à chaque token.

**Notons que ceci montre bien l'existence des matrice de lecture / ecriture dans le flux !** $W_V$ est ainsi la matrice de lecture, $W_O$ la matrice de projection.

Cette double action, "par token" et "par position" transforme
une matrice $[n _{seq}, dim]$ (la séquence) en une autre matrice $[n _{seq}, dim]$ (la sortie de la tête d'attention).

Cela semble être bien décrit en utilisant des produits tensoriels.
Je ne suis pas trop familier de ces notations, mais voici une idée de ce qu'il faut en tirer :

$M \otimes R$ représente une opération $M$ **par position** et une opération $R$ **par token**.

Ainsi,

- le calcul des *value* peut être écrit comme $(Id \otimes W_V).x$
- le calcul des *resultats* peut être écrit comme $(A \otimes Id).x$
- le calcul des *sorties* peut être écrit comme $(Id \otimes W_O).x$

Et le calcul global de la tête d'attention comme :

$$ (Id \otimes W_O) ~.~ (A \otimes Id) ~.~ (Id \otimes W_V) ~.~ x$$

Ce qui, se factorise : $(Id.A.Id \otimes W_O.Id.W_V) ~.~x$, soit au final :

$h = (A \otimes W_O.W_V)~.~x$

On voit dans cette écriture que $A$ travaille de façon séparée de $W_O.W_V$.

- $A$ selectionne quels tokens sont importants pour d'autres
- $W_O ~.~ W_V$ définit quelle information est lue dans un token et en comment elle est réinjectée.

Il suit alors une petite démonstration sur un produit de 2 tetes d'attentions (si l'on enchainait 2 tetes d'attention sans MLP) qui génère des **Virtual Attention heads**, un peu dans la lignée des **Virtual Weigths** présentés dans la section précédente.
Je ne la détaille pas, je ne sais pas encore à quoi ca sert.

