import argparse
from lib.describe_image import describe_image_command

def main() -> None:
    parser = argparse.ArgumentParser(prog="describe_image_cli.py",
                                     description="Describe or query an image from the data folder using multimodal search.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="""\
examples:
  NOTE: optional variables have a double dash "--" before the flag
  
  # Describe an image in the data folder
  python3 describe_image_cli.py --image '/Users/image.jpg'

  # Ask a question or provide a text query alongside an image
  python3 describe_image_cli.py --image '/Users/image.jpg' --query "What objects are on the table?"

  # Run with a text query only
  python3 describe_image_cli.py --query "sunset over mountains"
""",)
    parser.add_argument("--image", type=str, default=None, help="Name of image file with extension in the data folder (main directory)")
    parser.add_argument("--query", type=str, default=None, help="Textual query")

    args = parser.parse_args()

    if not args:
        print('No arguments supplied.')
        return

    result = describe_image_command(image = args.image, query = args.query)

if __name__ == '__main__':
    main()