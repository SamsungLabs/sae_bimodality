import time

from datasets import load_dataset


def load_dataset_with_backoff(url, streaming, split, max_retries=5, initial_delay=1, multiplier=2):
    retries = 0
    delay = initial_delay

    while retries < max_retries:
        try:
            # Attempt to load the dataset
            dataset = iter(load_dataset(url, streaming=streaming, split=split))
            return dataset
        except Exception as e:
            print(f"Attempt {retries + 1} failed: {e}")
            retries += 1
            if retries < max_retries:
                print(f"Retrying in {delay} seconds...")
                time.sleep(delay)
                delay *= multiplier  # Increase delay exponentially

    raise Exception(f"Failed to load dataset after {max_retries} retries")
