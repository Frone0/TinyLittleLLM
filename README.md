# TinyLittleLLM

It's an attempt to make a little language model. It was trained on Dostoevsky's books in Russian, but it can simply be retrained on anything else by just changing DataSet.txt. It has about 700k parameters.

## Example
One of the examples: almost every word is a real Russian word, and some pairs of words make some sense.

    Input first words: -- Привет
    ливо проговорили! -- подхватила она по крайней мере на уме, -- неожиданное устраивается! А ты, господа, после этого и прокурора; едума была к нему бы то же все слышали и было, что по собственной комнате? Заклад давно уже после отвращения злобных выражениях, с одним колеская, например, и вдруг простят, по крайней мере Митя, и дружелюбно пошел и стыдливо.

## Features

- It can be retrained on any text that is put into the dataset file

- It saves the model, so it only needs to be trained once

## The journey

At the start it was a simple bigram model. Then the first weights were added, then a few layers of neurons, and the final piece was adding attention and a Transformer, like in modern GPTs. Then it was trained on an online service (Google Colab), so it would be faster than on my own PC.

## How to run

- The file to run is main.py. The main training logic is in Transformer.py and Attention.py. The other files are the old models, except Dataset.py, which is used for collecting and preparing the data.