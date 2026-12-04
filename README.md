# IA_avancee

Ici, je vais placer des notes sur les techniques d'IA avancées (transformers et autres)

## Le coeur technique

- [l'architecture encodeur/décodeur](encoder_decoder.md)
- [les mécanismes d'attention](mecanisme_attention.md)

- Les Transformers :
    - [l'encodeur des transformers](encoder_transformers.md)
    - [le décodeur des transformers](decoder_transformers.md)
    - [les transformers](transformers.md)

- [La Tokenization](tokenization.md) pour l'embedding du langage naturel.

- Normalisations diverses
    - [batch normalisation](batch_norm.md)
    - [layer normalisation](layer_norm.md)

## quelques grands modeles :

- [GPT](GPT.md)
- De GPT à ChatGPT
- [BERT](BERT.md)
- les [Vision Transformers (ViT)](vit.md)

## Analyse du fonctionnement des transformers

- les circuits dans les transformers :
    - lien originel incluant le [residual stream](https://transformer-circuits.pub/2021/framework/index.html)
    - ma version du [residual stream](residual_stream.md)
    - ma version de [circuits in ViT](circuits_ViT.md)


## Remarques glanées ici et là

Pour améliorer ce qui précède ou enrichir...

- [layer norm in transformers](https://www.newline.co/@zaoyang/annotated-transformer-layernorm-explained--a0e93a57) **(Pré LN, Post LN)**
- [greedy search / beam search](https://www.width.ai/post/what-is-beam-search)
- les scaling laws (refs à trouver)

## Le Reinforcement Learning (RL)

Il mérite bien une section à lui tout seul.

- [RL](reinforcement_learning.md)