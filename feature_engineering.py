import pandas as pd
import numpy as np
import re

# class BaselineEngineer:
#     def transform(self, df):
#         df = df.copy()

#         # Name -> Title
#         df['Title'] = (
#             df['Name']
#             .str.extract(r',\s*([^.]*)\.', expand=False)
#             .str.strip()
#             .fillna('Unknown')
#         )

#         # Ticket -> TicketPrefix
#         def extract_ticket_prefix(ticket):
#             if pd.isna(ticket):
#                 return 'Unknown'

#             prefix = re.sub(r'\d+', '', str(ticket).upper())
#             prefix = re.sub(r'[^A-Z/]', '', prefix)
#             prefix = prefix.strip('/')

#             return prefix if prefix else 'NUMERIC'

#         df['TicketPrefix'] = df['Ticket'].apply(
#             extract_ticket_prefix
#         )

#         df['Deck'] = (
#             df['Cabin']
#             .str[0]
#             .fillna('Unknown')
#         )

#         # Remove original columns
#         df = df.drop(
#             columns=['PassengerId', 'Name', 'Ticket', 'Cabin']
#         )

#         return df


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