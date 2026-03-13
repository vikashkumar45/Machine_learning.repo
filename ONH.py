import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# Sample data
data = {
    "Color": ["Red", "Blue", "Green", "Red"]
}

df = pd.DataFrame(data)

# Create encoder
encoder = OneHotEncoder(sparse=False)

# Fit and transform
encoded = encoder.fit_transform(df[["Color"]])

# Convert to dataframe
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out())

print(encoded_df)