import argparse
from index import IndexManager
from document_process import DocumentProcessor
from generate_response import GenerateResponse


class RAGApplication:
    """Main application class for RAG system that handles document processing and query answering."""

    def __init__(self):
        """Initialize the RAG application."""
        self.index_manager = IndexManager()
        self.document_processor = DocumentProcessor()
        self.index_name = None
        self.generate_response = None

    def _get_file_list(self):
        """
        Prompt user for list of files to process.

        Returns:
            list: List of file paths.
        """
        print("\n" + "="*60)
        print("Document Processing Setup")
        print("="*60)
        file_input = input("Enter file paths (comma-separated or one per line, press Enter twice when done):\n").strip()
        
        files = []
        if ',' in file_input:
            # Comma-separated input
            files = [f.strip() for f in file_input.split(',') if f.strip()]
        elif file_input:
            # Single file or first file
            files.append(file_input)
        
        # Allow multiple line inputs
        while True:
            additional = input().strip()
            if not additional:
                break
            files.append(additional)
        
        return files

    def _get_index_name(self):
        """
        Prompt user for index name.

        Returns:
            str: Index name.
        """
        index_name = input("\nEnter index name: ").strip()
        if not index_name:
            raise ValueError("Index name cannot be empty")
        return index_name

    def setup(self, file_list=None, index_name=None):
        """
        Set up the RAG system: get file list, create index, and process documents.
        
        Args:
            file_list (list, optional): List of file paths. If None, prompts interactively.
            index_name (str, optional): Index name. If None, prompts interactively.
        """
        try:
            # Get file list
            if file_list is None:
                file_list = self._get_file_list()
            
            if not file_list:
                raise ValueError("No files provided")
            
            print(f"\nFiles to process: {file_list}")

            # Get index name
            if index_name is None:
                index_name = self._get_index_name()
            
            self.index_name = index_name
            print(f"Index name: {self.index_name}")

            # Create index
            print(f"\nCreating index '{self.index_name}'...")
            success = self.index_manager.create_index(self.index_name)
            if not success:
                print("Warning: Index creation may have failed, but continuing...")

            # Process documents
            print(f"\nProcessing {len(file_list)} file(s)...")
            for i, file_path in enumerate(file_list, 1):
                print(f"\n[{i}/{len(file_list)}] Processing: {file_path}")
                try:
                    self.document_processor.process_pdf(self.index_name, file_path)
                    print(f"✓ Successfully processed: {file_path}")
                except Exception as e:
                    print(f"✗ Error processing {file_path}: {e}")
                    continue

            # Initialize GenerateResponse
            self.generate_response = GenerateResponse(self.index_name)
            print(f"\n✓ Setup complete! Index '{self.index_name}' is ready for queries.")
            print("="*60)

        except Exception as e:
            print(f"\n✗ Setup failed: {e}")
            raise

    def query(self, query_text):
        """
        Process a single query and return the result.
        
        Args:
            query_text (str): The query to process.
            
        Returns:
            dict: Result dictionary with response and metadata.
        """
        if not self.generate_response:
            print("Error: Setup must be completed before running queries.")
            return None

        try:
            print(f"\nProcessing query: {query_text}")
            print("Generating response...")
            result = self.generate_response.generate(query_text)

            # Display results
            print("\n" + "-"*60)
            print("RESPONSE:")
            print("-"*60)
            print(result['response'])
            print("\n" + "-"*60)
            print(f"Query variations used: {len(result['query_variations'])}")
            print(f"Documents retrieved: {result['num_results']}")
            print(f"Top documents used: {len(result['top_documents'])}")
            print("-"*60)
            
            return result
        except Exception as e:
            print(f"\n✗ Error processing query: {e}")
            return None

    def run(self):
        """
        Main query loop: continuously ask for queries and generate responses.
        """
        if not self.generate_response:
            print("Error: Setup must be completed before running queries.")
            return

        print("\n" + "="*60)
        print("Query Interface")
        print("="*60)
        print("Enter your queries below. Type 'quit', 'exit', or 'q' to stop.")
        print("="*60)

        while True:
            try:
                # Get query from user
                query = input("\nQuery: ").strip()

                # Check for quit commands
                if query.lower() in ['quit', 'exit', 'q', '']:
                    print("\nExiting...")
                    break

                if not query:
                    continue

                # Process query
                self.query(query)

            except KeyboardInterrupt:
                print("\n\nInterrupted by user. Exiting...")
                break
            except Exception as e:
                print(f"\n✗ Error processing query: {e}")
                continue

    def cleanup(self):
        """
        Clean up the index after use.
        """
        if self.index_name:
            print(f"\nCleaning up index '{self.index_name}'...")
            try:
                success = self.index_manager.delete_index(self.index_name)
                if success:
                    print(f"✓ Index '{self.index_name}' deleted successfully.")
                else:
                    print(f"⚠ Warning: Index deletion may have failed.")
            except Exception as e:
                print(f"✗ Error deleting index: {e}")
        else:
            print("No index to clean up.")

    def start(self, file_list=None, index_name=None, query=None, interactive=True, cleanup=True):
        """
        Start the complete RAG application workflow.
        
        Args:
            file_list (list, optional): List of file paths for non-interactive mode.
            index_name (str, optional): Index name for non-interactive mode.
            query (str, optional): Single query to process in non-interactive mode.
            interactive (bool): Whether to run interactive query loop (default: True).
            cleanup (bool): Whether to cleanup index on exit (default: True).
        """
        try:
            # Setup: get files, create index, process documents
            self.setup(file_list=file_list, index_name=index_name)

            # Run query or query loop
            if query:
                # Non-interactive: process single query
                self.query(query)
            elif interactive:
                # Interactive: run query loop
                self.run()
            # else: setup only, no queries

        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
        except Exception as e:
            print(f"\n✗ Error: {e}")
        finally:
            # Cleanup: delete index if requested
            if cleanup:
                self.cleanup()
            print("\nApplication closed.")


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='RAG Application: Process documents and answer queries',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python main_app.py

  # Non-interactive: setup only
  python main_app.py --files test.pdf --index my_index

  # Non-interactive: setup and query
  python main_app.py --files test.pdf --index my_index --query "what is this about?"

  # Non-interactive: keep index after exit
  python main_app.py --files test.pdf --index my_index --query "test" --no-cleanup
        """
    )
    
    parser.add_argument(
        '--files', '-f',
        nargs='+',
        help='File paths to process (space-separated)'
    )
    
    parser.add_argument(
        '--index', '-i',
        help='Elasticsearch index name'
    )
    
    parser.add_argument(
        '--query', '-q',
        help='Single query to process (non-interactive mode)'
    )
    
    parser.add_argument(
        '--no-interactive',
        action='store_true',
        help='Disable interactive query loop (only process --query if provided)'
    )
    
    parser.add_argument(
        '--no-cleanup',
        action='store_true',
        help='Do not delete index on exit'
    )
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    
    app = RAGApplication()
    
    # Determine mode
    non_interactive = args.files is not None or args.index is not None or args.query is not None
    interactive_mode = not args.no_interactive and not non_interactive
    
    app.start(
        file_list=args.files,
        index_name=args.index,
        query=args.query,
        interactive=interactive_mode,
        cleanup=not args.no_cleanup
    )

