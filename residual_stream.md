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

Le point important pour la suite, est que la "lecture" comme l' "écriture" sont effectuées par des opérations matricielles, donc des projections linéaires. Ceci induit :

- que les composants d'un bloc peuvent **sélectionner des informations** en entrée si celles ci sont dans des sous-espaces spécifiques de l'espace d'embedding du flux résiduel.
- que les **informations en sortie d'un bloc peuvent être rangées** dans des sous espaces spécifiques de l'espace d'embedding du flux résiduel.

Selon les auteurs, ce flux résiduel a une structure profondément linéaire car les couches lisent avec une projection linéaire et re-projettent leurs sorties avec une projection linéaire.
**Je comprend l'idée, mais je ne sais pas s'ils parlent de leur modèle jouet, ou de tous les modèles, qui incluent pourtant des non-linéarités... à revoir**

**Premiere relecture : les calculs présentés dans la section suivante permettent, je crois de s'affranchir de la condition de linéarité dans les couches**


## Le flux résiduel comme moyen de communication entre couches

Globalement, on voit aisément dans le schéma de la section précèdente qu'une couche donne des informations à la couche suivante. Le schéma ci-dessous (partie gauche) montre plus précisément comment ceci est effectué :

![poids virtuels](Images\virtual_weights1.png)

Quelques notations : Disons que dans une couche (pour le moment, non indicée),
- le flux résiduel entrant est $x_in$.
- on note $in$ l'entrée lue par $W_I$. On a $in = W_I in$
- on note $out$ la sortie de la couche.
- notons $L$ l'action de la couche. On a $out = L(in)$ 
- on note $r$ la sortie après projetée par $W_O$ avant ré-injection. On a $r = W_O out$
- le flux résiduel sortant est $x_out$

On a donc 

$$ x_out = x_in + r = x_in + W_O out = x_in + W_O L(in)$$

ou encore

$$ x_out = x_in + W_O L(W_I x_in) $$

Mais ce qui nous intéresse est plus simple c'est le flux résiduel sortant de la couche en fonction de la sortie de la couche avant re projection :

$ x_out = x_in + r = x_in + W_O out$

Si l'on s'intéresse à l'action de la couche 2, et que l'on indice maintenant le numéro de couche.

l'entrée lue dans le flux résiduel par la couche 2 est : $in^2 = W_I^2 x_in^2$.

Or $x_in^2 = x_out^1 = x_in^1 + W_O^1 out$

On a donc : 
$$in^2 = W_I^2 (x_in^1 + W_O^1 out)$$

Si l'on développe, on obtient :

$$in^2 = W_I^2 x_in^1 + W_I^2 W_O^1 out)$$

On voit que le calcul matriciel $W_I^2 W_O^1$ permet de lire
les informations en sortie de la couche 1, et de les injecter dans la couche 2.

**Remarque** : *Pour ce qui précède, peu importe que l'opération $L$ faite dans une couche soit linéaire ou non.*

De l'équation précédente, les auteurs proposent la notion de poids virtuels, qui sont présentés dans la partie droite de la figure précédente.

On a vu que ces poids virtuels connectent la sortie de la couche 1 
à l'entrée de la couche 2. Ces poids sont une matrice, virtuelle, car jamais réellement calculée, mais qui s'écrirait $W_I^2 W_O^1$.

Par récurrence, on a exactement le même principe **entre une couche et toute couche ultérieure**.

Les auteurs ajoutent, comme précisé dans la présentation générale du concept, que si les couches utilisent des sous espaces différents de l'espace d'embedding du flux résiduel, une couche peut envoyer **différentes informations** à **différentes couches ultérieures**.

Ceci est précisé ci-dessous :

![communication via sub space ](Images\subspace_communication.png)

Voilà le début !






