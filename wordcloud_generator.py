"""Save word clouds of the positive and negative reviews to reports/."""
from pathlib import Path

import pandas as pd
from wordcloud import WordCloud

from src import config


def main():
    df = pd.read_csv(config.CLEAN_DATA_PATH).dropna(subset=["clean_text", "target"])
    output_dir = Path(config.BASE_DIR) / "reports"
    output_dir.mkdir(exist_ok=True)

    for target, name in [(1, "positive"), (0, "negative")]:
        text = " ".join(df.loc[df["target"] == target, "clean_text"])
        cloud = WordCloud(width=1200, height=600, background_color="white").generate(text)
        path = output_dir / f"wordcloud_{name}.png"
        cloud.to_file(str(path))
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
