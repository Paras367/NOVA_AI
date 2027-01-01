"""Let NOVA write.  Usage: python write.py "One morning, the farmer" """
import sys

from chat.storyteller import tell
from utils.config import utf8_console


def main():
    utf8_console()
    start = " ".join(sys.argv[1:]) or "One morning,"
    for number in range(1, 4):
        text = tell(start)
        if text is None:
            sys.exit("Train the writer first: python train_writer.py")
        print(f"\n{number}. {text}")


if __name__ == "__main__":
    main()
