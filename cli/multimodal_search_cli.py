import argparse
from lib.multimodal_search import verify_image_embedding_command, image_search_command, multimodal_search_command

def main():
    
    parser = argparse.ArgumentParser(prog="multimodal_search_cli.py",
                                     description="Run image-only and multimodal (text + image) searches.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog= """\
    examples:
    NOTE: optional variables have a double dash "--" before the flag

    # Check embedding dimensions for one or more images
    python3 multimodal_search_cli.py verify-image-embedding '/Users/img1.jpg '/Users/img2.png'

    # Search using a single image
    python3 multimodal_search_cli.py image-search '/Users/img1.jpg'

    # Search using a text prompt and one or more images
    python3 multimodal_search_cli.py multimodal-search "red running shoes" '/Users/img1.jpg' '/Users/img2.png'
    """)
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    # Check of embedding dimensions of one or multiple images
    verif_img_embedding_parser = subparsers.add_parser("verify-image-embedding", help="Retrieve dimensions of image embeddings")
    verif_img_embedding_parser.add_argument("image_paths", type=str, nargs="+", help="One or many local image paths")
    # Single image search
    image_search_parser = subparsers.add_parser("image-search", help="Perform search using a single image, with no text prompt")
    image_search_parser.add_argument("image_path", type=str, help="A single local image path")
    # Full multimodal search
    multimodal_search_parser = subparsers.add_parser("multimodal-search", help="Perform a search using a prompt and one or multiple images")
    multimodal_search_parser.add_argument("prompt", type=str, help="A text prompt for the search")
    multimodal_search_parser.add_argument("image_paths", type=str, nargs="+", help="One or many local image paths")
        

    args = parser.parse_args()

    # Check that at least one argument was supplied
    #if not args.query and not args.image_path:
    #    print("No query or image was supplied.")
    #    return

    match args.command:
        case "verify-image-embedding":
            verify_image_embedding_command(args.image_paths)
        case "image-search":
            image_search_command(args.image_path)
        case "multimodal-search":
            multimodal_search_command(args.prompt, args.image_paths)

if __name__ == "__main__":
    main()