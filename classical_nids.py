# Libraries 
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


class ClassicalNIDS:
    """Random Forest baseline NIDS: preprocessing, training, evaluation, persistence and inference."""

    def __init__(self, target_column='label', test_size=0.2, random_state=42, drop_duplicates=True):
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        # Remove exact duplicate flows before splitting, so identical rows cannot sit in both train and test
        self.drop_duplicates = drop_duplicates

        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        # Category -> code mapping per string column, learned on the TRAIN split only.
        # None means "legacy model" (saved before this fix): fall back to per-call encoding.
        self.category_maps = None

        # Encoded but unscaled train features, kept so CV / tuning can re-fit the scaler per fold
        self._X_train_unscaled = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.y_pred = self.y_pred_proba = None

    # ------------------------------------------------------------------ helpers
    @property
    def classes_(self):
        return self.label_encoder.classes_

    @staticmethod
    def _fit_category_maps(X):
        """Learn a category -> code mapping for each string column (call on TRAIN data only)"""
        return {col: {cat: code for code, cat in enumerate(sorted(X[col].astype(str).unique()))}
                for col in X.select_dtypes(include='object').columns}

    def _encode_categoricals(self, X):
        """Encode string columns with the mappings learned at training time.
        Categories never seen in training are mapped to -1."""
        X = X.copy()
        if self.category_maps is None:
            # Legacy models: encoder fitted per call (inconsistent codes; kept only so old .pkl files still load)
            for col in X.select_dtypes(include='object').columns:
                X[col] = LabelEncoder().fit_transform(X[col].astype(str))
            return X
        for col, mapping in self.category_maps.items():
            if col in X.columns:
                X[col] = X[col].astype(str).map(mapping).fillna(-1).astype(np.int64)
        # Any remaining string column was numeric at training time -> coerce back to numbers
        for col in X.select_dtypes(include='object').columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')
        return X

    def _deduplicate(self, df):
        """Drop exact duplicate rows (all features + label), keeping the first occurrence.
        Also reports feature-identical rows that carry different labels (left in place)."""
        n_before = len(df)
        dup_mask = df.duplicated(keep='first')
        removed_per_class = df.loc[dup_mask, self.target_column].value_counts().sort_index()
        df = df.loc[~dup_mask].reset_index(drop=True)

        print(f"Duplicates removed: {dup_mask.sum()} of {n_before} rows "
              f"({dup_mask.mean() * 100:.2f}%) -> {len(df)} unique rows")
        if len(removed_per_class):
            print("Duplicates removed per class:")
            print(removed_per_class.to_string())

        feature_cols = [c for c in df.columns if c != self.target_column]
        conflicts = df.duplicated(subset=feature_cols, keep=False)
        if conflicts.any():
            print(f"Warning: {conflicts.sum()} rows share identical features but have different labels "
                  f"(kept; they are inherently ambiguous).")
        return df

    def _cv_pipeline(self, estimator):
        """Scaler + model, so the scaler is re-fitted inside every CV fold (no fold leakage)."""
        return Pipeline([('scaler', StandardScaler()), ('rf', estimator)])

    def _require_model(self):
        if self.model is None:
            raise RuntimeError("Model not trained or loaded yet.")

    # --------------------------------------------------------------------- data
    def preprocess(self, df):
        """(Optionally) drop exact duplicate flows, then a stratified train/test split, then fit the categorical encoders and the scaler
        on the train split only and apply them to both splits (Prevent data leakage)."""
        if self.drop_duplicates:
            df = self._deduplicate(df)

        X = df.drop(columns=self.target_column)
        self.feature_columns = X.columns.tolist()
        y = self.label_encoder.fit_transform(df[self.target_column])

        print("Class distribution:")
        print(df[self.target_column].value_counts().sort_index().to_string())

        X_train_raw, X_test_raw, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        # Fit on train only, then apply to train and test
        self.category_maps = self._fit_category_maps(X_train_raw)
        X_train_enc = self._encode_categoricals(X_train_raw)
        X_test_enc = self._encode_categoricals(X_test_raw)

        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(X_train_enc)
        self.X_test = self.scaler.transform(X_test_enc)
        self._X_train_unscaled = X_train_enc.to_numpy()
        print(f"Train: {self.X_train.shape} | Test: {self.X_test.shape} | "
              f"Features: {len(self.feature_columns)}")
        return self

    def transform(self, df):
        """Apply the fitted feature pipeline (select -> encode -> scale) to new flows."""
        missing = set(self.feature_columns) - set(df.columns)
        if missing:
            raise ValueError(f"Data is missing required features: {sorted(missing)}")
        return self.scaler.transform(self._encode_categoricals(df[self.feature_columns]))

    # ----------------------------------------------------------------- training
    def train(self, n_estimators=200, max_depth=20, min_samples_leaf=1, n_jobs=-1, verbose=0):
        start = time.time()
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=self.random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        ).fit(self.X_train, self.y_train)
        print(f"Training completed in {time.time() - start:.2f} s")
        return self

    def tune(self, param_grid=None, cv=3):
        """Grid search on the train split only; the scaler is re-fitted inside each fold.
        param_grid uses plain RandomForest parameter names, as before."""
        if self._X_train_unscaled is None:
            raise RuntimeError("Run preprocess() first.")
        param_grid = param_grid or {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, 30, None],
            'min_samples_leaf': [1, 2, 4],
        }
        search = GridSearchCV(
            self._cv_pipeline(RandomForestClassifier(random_state=self.random_state, n_jobs=-1)),
            param_grid={f'rf__{k}': v for k, v in param_grid.items()},
            cv=cv, n_jobs=-1, verbose=2, scoring='f1_weighted',
        ).fit(self._X_train_unscaled, self.y_train)
        best_params = {k.removeprefix('rf__'): v for k, v in search.best_params_.items()}
        print(f"Best parameters: {best_params} | Best CV score: {search.best_score_:.4f}")
        # The refit pipeline's scaler was fitted on the full train split, i.e. it equals self.scaler,
        # so the bare RF works with self.X_train / self.X_test / transform().
        self.model = search.best_estimator_.named_steps['rf']
        return best_params

    def cross_validate(self, cv=5):
        """k-fold accuracy on the TRAIN split only (the test split stays unseen).
        The scaler is re-fitted inside every fold."""
        self._require_model()
        if self._X_train_unscaled is None:
            raise RuntimeError("Run preprocess() first.")
        scores = cross_val_score(
            self._cv_pipeline(clone(self.model)),
            self._X_train_unscaled, self.y_train,
            cv=cv, scoring='accuracy', n_jobs=-1,
        )
        print(f"CV scores: {scores}")
        print(f"Mean CV accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        return scores

    # --------------------------------------------------------------- evaluation
    def evaluate(self):
        """Metrics on the held-out test split."""
        self._require_model()
        self.y_pred = self.model.predict(self.X_test)
        self.y_pred_proba = self.model.predict_proba(self.X_test)

        labels = np.arange(len(self.classes_))
        target_names = [str(c) for c in self.classes_]

        # AUC is undefined when a class is absent from the test split -> NaN instead of crashing
        try:
            if len(labels) == 2:
                auc = roc_auc_score(self.y_test, self.y_pred_proba[:, 1])
            else:
                auc = roc_auc_score(self.y_test, self.y_pred_proba, multi_class='ovr', labels=labels)
        except ValueError as err:
            print(f"AUC not computed: {err}")
            auc = np.nan

        metrics = {
            'accuracy': accuracy_score(self.y_test, self.y_pred),
            'precision': precision_score(self.y_test, self.y_pred, average='weighted'),
            'recall': recall_score(self.y_test, self.y_pred, average='weighted'),
            'f1_score': f1_score(self.y_test, self.y_pred, average='weighted'),
            'auc_score': auc,
        }

        print("=" * 50)
        for name, value in metrics.items():
            print(f"{name:<10} {value:.4f}")
        print("=" * 50)
        print(classification_report(self.y_test, self.y_pred, labels=labels,
                                    target_names=target_names, zero_division=0))
        return metrics

    def predict(self, df):
        """Return (decoded labels, class probabilities) for new flows."""
        self._require_model()
        X = self.transform(df)
        assert X.shape[1] == len(self.feature_columns), \
            f"Expected {len(self.feature_columns)} features, got {X.shape[1]}"
        return self.label_encoder.inverse_transform(self.model.predict(X)), self.model.predict_proba(X)

    def validate(self, df, benign_label='benign', save_path=None, benign_validation=False):
        """External validation on labelled flows; percentages, FP rate over all samples."""
        y_true = df[self.target_column].to_numpy()
        df = df.loc[:, self.feature_columns]
        y_pred, _ = self.predict(df)

        accuracy =  accuracy_score(y_true, y_pred) * 100
        f1_weighted = f1_score(y_true, y_pred, average='weighted') * 100
        f1_macro = f1_score(y_true, y_pred, average='macro') * 100
        false_positive = np.mean((y_pred != benign_label) & (y_true == benign_label)) * 100
        false_negative = np.mean((y_pred == benign_label) & (y_true != benign_label)) * 100

        if benign_validation:
            metrics = {
                'accuracy': accuracy,
                'false_positive': false_positive
            } 
        else:
            metrics = {
                'accuracy': accuracy,
                'f1_weighted': f1_weighted,
                'f1_macro': f1_macro,
                'false_positive': false_positive,
                'false_negative': false_negative
            }

        for name, value in metrics.items():
            print(f"{name:<15} {value:.2f}%")
        print('Test data labels:', np.unique(y_true))
        print("Predicted labels:")
        print(pd.Series(y_pred).value_counts().to_string())

        # Columns: every label seen in truth or predictions; rows: only true labels present
        labels = sorted(set(y_true) | set(y_pred), key=str)
        self._plot_confusion(y_true, y_pred, labels, save_path=save_path)

    # -------------------------------------------------------------------- plots
    @staticmethod
    def _plot_confusion(y_true, y_pred, labels, save_path=None):
        """Row-normalised confusion matrix; rows for labels absent from y_true are hidden."""
        cm = confusion_matrix(y_true, y_pred, labels=labels, normalize='true')
        true_present = set(y_true)
        rows = [i for i, label in enumerate(labels) if label in true_present]

        plt.figure(figsize=(10, max(3, 0.8 * len(rows) + 1.5)))
        sns.heatmap(cm[rows], annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1,
                    xticklabels=[str(l) for l in labels],
                    yticklabels=[str(labels[i]) for i in rows])
        plt.title('Confusion Matrix (Normalized)')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrix(self, save_path=None):
        if self.y_pred is None:
            raise RuntimeError("Run evaluate() first.")
        decode = self.label_encoder.inverse_transform
        self._plot_confusion(decode(self.y_test), decode(self.y_pred), list(self.classes_), save_path)

    def plot_feature_importance(self, top_n=20, save_path=None):
        self._require_model()
        importance = (pd.DataFrame({'feature': self.feature_columns,
                                    'importance': self.model.feature_importances_})
                      .sort_values('importance', ascending=False)
                      .head(top_n))
        print(importance.to_string(index=False))
        print("As list:", importance['feature'].tolist())

        plt.figure(figsize=(12, 8))
        sns.barplot(x='importance', y='feature', data=importance)
        plt.title(f'Top {top_n} Feature Importance')
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    # -------------------------------------------------------------- persistence
    def save_model(self, filepath):
        self._require_model()
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'category_maps': self.category_maps,
        }, filepath)
        print(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        saved = joblib.load(filepath)
        nids = cls(target_column=saved['target_column'])
        nids.model = saved['model']
        nids.scaler = saved['scaler']
        nids.label_encoder = saved['label_encoder']
        nids.feature_columns = saved['feature_columns']
        nids.category_maps = saved.get('category_maps')  # None for models saved before the leakage fix
        if nids.category_maps is None:
            print("Warning: legacy model without stored category mappings; retrain to get consistent encoding.")
        print(f"Model loaded from {filepath} | classes: {list(nids.classes_)}")
        return nids

def read_flows(path, columns=None, label='label', exclude_labels=None, nrows=None):
    """
    Read a flow CSV.

    columns        : keep only these feature columns (+ label); names absent from the file are ignored
    exclude_labels : drop rows whose label is in this list (e.g. MIRAI_LABELS)
    """
    keep = None if columns is None else set(columns) | {label}
    df = pd.read_csv(path, usecols=None if keep is None else (lambda c: c in keep),
                     nrows=nrows, low_memory=False)
    if exclude_labels is not None:
        df = df[~df[label].isin(exclude_labels)].reset_index(drop=True)
    return df

def train_and_evaluate(df, model_path=None, importance_top_n=15, cv=None, save_cm_path=None, save_fi_path = None, **rf_params):
    """Preprocess -> train -> evaluate -> plot -> save. Returns (nids, metrics)."""
    nids = ClassicalNIDS().preprocess(df)
    nids.train(**rf_params)
    metrics = nids.evaluate()
    if cv:
        nids.cross_validate(cv=cv)
    nids.plot_confusion_matrix(save_path=save_cm_path)
    if importance_top_n:
        nids.plot_feature_importance(top_n=importance_top_n, save_path=save_fi_path)
    if model_path:
        nids.save_model(model_path)
    return nids, metrics

def fix_multicollinearity(df, correlation_threshold=0.9, verbose=False):
    """Drop features whose |correlation| with an earlier feature exceeds the threshold."""
    df = df.copy()
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        df[col] = df[col].astype('category').cat.codes

    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack()
    pairs = pairs[pairs > correlation_threshold]
    for (a, b), value in pairs.items():
        print(f"High correlation detected: {b} and {a} with correlation {value:.2f}")

    multicolinear_columns = set(pairs.index.get_level_values(1))
    clean_df = df.drop(columns=list(multicolinear_columns))

    if verbose:
        print("Categorical columns:", cat_cols)
        print(f"{len(multicolinear_columns)} columns dropped (>{correlation_threshold * 100:.0f}%): "
              f"{multicolinear_columns}")

    plt.figure(figsize=(12, 8))
    sns.heatmap(clean_df.corr(), annot=False, cmap="coolwarm", cbar=True)
    plt.title("Feature Correlation Heatmap with Multicollinearity Fixed")
    plt.show()
    return clean_df, multicolinear_columns