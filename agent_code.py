def run_pipeline(df, target_column):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import GridSearchCV
    from sklearn.feature_selection import SelectKBest, f_classif
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    selector = SelectKBest(f_classif, k=4)
    X = selector.fit_transform(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    param_grid = {
        'learning_rate': [0.1, 0.05, 0.01, 0.005, 0.001],
        'n_estimators': [100, 200, 500, 1000, 2000],
        'max_depth': [3, 5, 7, 10, 15]
    }
    model = GradientBoostingClassifier(random_state=42)
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    y_pred = grid_search.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred)
    }
    return metrics