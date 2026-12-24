# Tutorial

No knowledge of machine learning is needed. Each part can be the last one.

*En français : [TUTORIAL.fr.md](TUTORIAL.fr.md)*

## 1. The simulation, one minute

1. Install [Python 3.11 or newer](https://www.python.org/downloads/). On Windows, tick **Add python.exe to PATH**.
2. Start `start.cmd` (Windows) or `./start.sh`. A window stays open: it is the application. Your browser shows the interface.
3. Click **Start the simulation**.

You are now in a project. The seven signs at the top are its stages. A sign is struck once the stage has been verified, and the pattern inside
comes from the fingerprint of its content: change one setting, and the pattern will be different.

![The rail of a project](images/training.jpg)

4. **Preflight**: click **Measure now**, then **Continue with the training**.
5. **Training**: click **Start the training**. Look at the two curves. The training loss falls, the validation loss does not. The toy
   memorises its examples more than it understands them. Real models do the same when there are too few examples.
6. **Evaluation**: start it, then read the verdict. *Improvement demonstrated, with regressions*: the gain is above the goal and unlikely
   to come from chance, but the toy claims false proofs too often.
7. Look at **Hand-written rules** in the chart. Fewer than eighty lines of code, without any model, get 21 right out of 72. Always check that your model does
   better than that before you ship it.
8. **Export**: another process reloads the files and must write the same text.

Nothing was downloaded, and the model was a toy. What you learned is the path.

## 2. Real libraries, tiny model, about ten minutes after the download

This part uses PyTorch, Transformers, PEFT and TRL for real, on your processor.

1. In the panel on the right, under **Training environments**, click **Install** next to Processor. The exact size is shown first.
2. Go to **Models**, click **Make a micro model** and choose the Forge Diagnostic dataset. A network of about one million weights is created and
   learns the shape of the answers. It takes three to five minutes.
3. Go back to **Projects**, create a project, then choose the dataset and this micro model.
4. In **Preflight**, use **Rehearse three steps**. The estimate is now joined by measured values: seconds per step and peak memory.
5. Train, evaluate, export as before.

Expect the verdict *Improvement not demonstrated*, with almost no correct answer. A network of one million weights cannot understand these
questions, and the report says so. What this part proves is written under the training: gradients, adapter changed, base model intact, saved file identical,
reloaded and generating.

## 3. A real model

You need an NVIDIA card. Tested once, with an RTX 4060 of 8 GB under Windows: the training used 2 GB of graphics memory and lasted five minutes, the evaluation
eighteen. Windows must also be able to promise about 6 GB of ordinary memory: close a few programs if the preflight complains.

1. Close programs that use the graphics card. The panel on the right shows what is free.
2. Install the **NVIDIA graphics card** environment.
3. In **Models**, compare the needs in the catalog with your free memory, then download Qwen2.5-0.5B-Instruct.
4. Always rehearse before you train. If the peak is close to what is free, shorten the context or choose QLoRA.

## 4. Your own data

A good first task is narrow and checkable: classify, extract, answer in a fixed format. Two hundred varied examples are worth more than
two thousand copies of the same sentence.

1. Prepare a CSV file with a question, the expected answer, and if possible a column that names the situation:

   ```
   question,answer,topic
   "The invoice shows two amounts, which one is due?","The total including tax.",invoice-total
   ```

2. In **Datasets**, import it. Check the columns, then settle each point: repeats, contradictions, credentials, personal data.
3. Look at **Splits**. The column of the situation is the most important choice of all. If ten examples come from the same situation, they must
   be on the same side, otherwise the test measures memory.
4. Give the source and the licence, then seal. A sealed dataset no longer changes, so two trainings can be compared.
5. Choose the success criteria in the preflight, before you train. Ask yourself what gain would make you use the model.

## When the verdict disappoints

It is the most frequent result, and a useful one.

| What you see | What usually helps |
|---|---|
| Training loss falls, validation does not | More varied situations, fewer passes |
| Neither falls | A higher learning rate, a check of the columns and of a few examples |
| The gain is real but the interval contains zero | More test families, so that chance weighs less |
| The careful prompt does as well | Use the prompt, it is cheaper |
| General knowledge drops | A lower rank or learning rate |

Do not try twenty recipes and keep the best score: with enough attempts, chance wins. The report counts how many times a test set
has been used, and warns you.
