import pandas as pd
import numpy as np
import re

class FeatureEngineer:
    def transform(self, df):
        df = df.copy()

        # use regular expressions to extract forms of address from Name
        df['Title'] = df.Name.str.extract(r",\s*([^.]*)\.")[0]

        # Cabin -> deck name
        # Create a new feature indicating whether the cabin value was missing.

        df['Deck'] = (df['Cabin'].str[0].fillna('Unknown'))

        # Ticket -> prefix, number, group count, размер группы
        df['TicketPrefix'] = (
            df.Ticket
            .str.replace(r'\d', '', regex=True)
            .str.replace(r'[.\ ]', '', regex=True)
            .str.replace(r'[./ ]', '', regex=True)
            .replace('', 'NoPrefix')
        )

        df["TicketNumber"] = pd.to_numeric(
            df["Ticket"].str.extract(r"(\d+)$")[0],
            errors="coerce"
        )

        df['TicketGroupSize'] = df.groupby('Ticket')['Ticket'].transform('size')

        df = df.drop(columns=["Name", "Cabin", "Ticket"])

        return df