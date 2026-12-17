"""TORmer's commands:  python -m tormer <command> [arguments]

  ask                     ask questions in the terminal, until an empty line
  ask "question" ...      one or more questions, each with everything that led to the answer
  ask --complete "text"   let the model continue a text
  app [--port 8001]       the web page at http://127.0.0.1:8000 (stop with Ctrl+C)
  datagen [seed]          the tokenizer and the training data, written to out/
  train [--resume]        train the transformer (about 90 minutes); train --check checks the gradients first
  train_torch             the same training in PyTorch, on the graphics card (minutes); train_torch --check first
  retriever               train the search (about 3 minutes)

Each part also checks itself, for example:  python -m tormer.knowledge.base,  python -m tormer.graph.graph
The measurements live in evaluation/, for example:  python evaluation/evaluate.py --final
"""
import runpy
import sys

COMMANDS = {'ask': 'tormer.engine', 'app': 'tormer.api.app', 'datagen': 'tormer.training.datagen',
            'train': 'tormer.training.train', 'train_torch': 'tormer.training.train_torch', 'retriever': 'tormer.retrieval.retriever'}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    module = COMMANDS[sys.argv[1]]
    sys.argv = [module] + sys.argv[2:]
    runpy.run_module(module, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
