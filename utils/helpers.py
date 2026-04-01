import os

def ensure_dir_exists(directory):
    """
    Create directory if it doesn't exist.
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"✅ Created directory: {directory}")

def print_section(title):
    """
    Pretty print section headers.
    """
    print("\n" + "="*8 + f" {title} " + "="*8)
