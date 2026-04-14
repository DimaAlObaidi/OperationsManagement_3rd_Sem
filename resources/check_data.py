import pandas.api.types as ptypes

def check_solutions(X, y):
    assert "sales" not in X.columns, "X should not contain the target column 'sales'."
    assert len(X.columns) == 4, "X should contain exactly 4 feature columns."
    assert y.name == "sales", "y should be the 'sales' column."
    assert all(ptypes.is_numeric_dtype(X[col]) for col in X.columns), "Wait a minute! you are giving strings but a model can only work with numbers!"
    assert ptypes.is_numeric_dtype(y), "y must be numeric."
    print("Well done — your data is ready for the model.")
    

def create_new_dataset(data):
    data_clean = data.copy()
    data_clean["promotion"] = data_clean["promotion"].map({"No": 0, "Yes": 1})
    data_clean["rain"] = data_clean["rain"].map({"No": 0, "Yes": 1})
    data_clean["weekday"] = data_clean["weekday"].map({
        "Monday": 1,
        "Tuesday": 2,
        "Wednesday": 3,
        "Thursday": 4,
        "Friday": 5,
        "Saturday": 6,
        "Sunday": 7
    })

    X = data_clean[["temperature", "promotion", "weekday", "rain"]]
    y = data_clean["sales"]
    return X, y


def convert_string_to_numbers(data):
    data_clean = data.copy()
    data_clean["Best_Decision"] = data_clean["Best_Decision"].map({"Expand": 0, "DoNothing": 1, "Move":2})
    return data_clean