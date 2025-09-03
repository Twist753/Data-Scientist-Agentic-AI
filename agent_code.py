def run_pipeline(df, target_column):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import RandomizedSearchCV
    X = df.drop(target_column, axis=1)
    y = df[target_column].values.ravel()
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    param_grid = {
        'n_estimators': [100, 200, 500],
        'max_depth': [5, 10, 15],
        'min_samples_split': [2, 5],
        'learning_rate': [0.1, 0.05, 0.01]
    }
    model = GradientBoostingClassifier(random_state=42)
    randomized_search = RandomizedSearchCV(model, param_grid, cv=5, scoring='accuracy', n_iter=10)
    randomized_search.fit(X_train, y_train)
    y_pred = randomized_search.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred)
    }
    return metrics