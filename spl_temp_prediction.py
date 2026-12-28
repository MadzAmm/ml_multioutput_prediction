import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    from sklearn.svm import SVR
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, KFold
    from sklearn.compose import ColumnTransformer, make_column_transformer
    from sklearn.preprocessing import RobustScaler, TargetEncoder
    from sklearn.metrics import r2_score, median_absolute_error, PredictionErrorDisplay, root_mean_squared_error, classification_report, confusion_matrix, ConfusionMatrixDisplay
    from sklearn.inspection import permutation_importance


    return (
        ColumnTransformer,
        ConfusionMatrixDisplay,
        HistGradientBoostingRegressor,
        KFold,
        MultiOutputRegressor,
        Pipeline,
        PredictionErrorDisplay,
        RandomForestRegressor,
        RandomizedSearchCV,
        Ridge,
        RobustScaler,
        SVR,
        TargetEncoder,
        classification_report,
        confusion_matrix,
        cross_val_score,
        make_column_transformer,
        make_pipeline,
        median_absolute_error,
        np,
        pd,
        permutation_importance,
        r2_score,
        root_mean_squared_error,
        train_test_split,
    )


@app.cell
def _(pd):
    df = pd.read_csv("./src/dataset/indonesia_mbg_nationwide_enriched_2026.csv")
    df.head(3)
    return (df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Dataset Inspection
    """)


@app.cell
def _(df, pd):
    def inspector(df):
        res_ins = pd.DataFrame({
            "dtype" : df.dtypes,
            "unique" : df.nunique(),
            "n_missing" : df.isnull().sum(),
            "sample" : df.iloc[0]
        })
        return res_ins

    inspector(df)
    return (inspector,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Downcasting
    """)


@app.cell
def _(df, inspector, pd):
    for col in [col for col in df.columns.tolist() if col not in  ['distribution_id', 'cot_nutrition_logistics_rationale']]:
        if df[col].dtypes == 'str':
            df[col] = df[col].astype('category')
        elif df[col].dtypes == 'int':
            df[col] = pd.to_numeric(df[col], errors='coerce', downcast='integer')
        elif df[col].dtypes == 'float':
            df[col] = pd.to_numeric(df[col], errors='coerce', downcast='float')
        else:
            df[col] = df[col].astype('str')

    inspector(df)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Descriptive Statistic
    """)


@app.cell
def _(df):
    df.describe(include='all').T


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### separating features into general and pre-dispatch
    """)


@app.cell
def _(df):
    TARGET = ['spoilage_risk_index', 'food_arrival_temperature_celsius']

    # for investigation
    general_features = [col for col in df.columns.tolist() if col not in ['distribution_id', 'cot_nutrition_logistics_rationale', 'confidence_score']+TARGET]

    # pre dispatch 
    f_pre = [
        'delivery_distance_km',
        'delivery_transport_mode',
        'regional_cluster',
        'province',
        'kitchen_daily_capacity_portions',
        'beneficiary_category',
        'protein_type',
        'estimated_calories_kcal',
        'estimated_protein_grams',
        'local_farmer_sourcing_pct',
        'raw_ingredient_cost_per_portion_idr'
    ] 
    return TARGET, f_pre, general_features


@app.cell
def _(
    HistGradientBoostingRegressor,
    KFold,
    PredictionErrorDisplay,
    RandomForestRegressor,
    Ridge,
    RobustScaler,
    SVR,
    TargetEncoder,
    cross_val_score,
    make_column_transformer,
    make_pipeline,
    pd,
    permutation_importance,
    r2_score,
    root_mean_squared_error,
    train_test_split,
):
    class RunScenario:
        def __init__(self, df, test_size=0.2, cv_splits=5, random_state=42):
            self.df = df
            self.test_size = test_size
            self.cv_splits = cv_splits
            self.random_state = random_state
            self.fitted_ = {}
            self.Xts_ = None
            self.yts_ = None
            self.cv = KFold(self.cv_splits, shuffle=True, random_state=self.random_state)

        def models(self, Xtr, rs_n_estm = 400, hgb_max_iter = 500, hgb_lr = 0.05, r_alpha = 1.5, svr_c = 1.5):
            cat_cols = Xtr.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
            num_cols = Xtr.select_dtypes(include=['number']).columns.tolist()
    
            prep= make_column_transformer((TargetEncoder(cv=self.cv, target_type="continuous"), cat_cols), (RobustScaler(), num_cols))
    
            return {
                'RandomForest': make_pipeline(prep, RandomForestRegressor(n_estimators=rs_n_estm, n_jobs=-1, random_state=self.random_state)),
                'HistGradBoost': make_pipeline(prep, HistGradientBoostingRegressor(max_iter=hgb_max_iter, learning_rate=hgb_lr, random_state=self.random_state, verbose=1)),
                'Ridge': make_pipeline(prep, Ridge(alpha=r_alpha)),
                'SVR': make_pipeline(prep, SVR(C=svr_c))
            }

        def run_models(self, X_cols, y_col):
            X = self.df[X_cols]
            y = self.df[y_col]
    
            Xtr, Xts, ytr, yts = train_test_split(X, y, test_size=self.test_size, random_state=self.random_state)
            rows = []
    
            for mname, model in self.models(Xtr).items():
                cv_score = cross_val_score(model, Xtr, ytr, cv=self.cv, n_jobs=-1)
                pred = model.fit(Xtr, ytr).predict(Xts)
                rows.append({
                    "model": mname,
                    "cv": cv_score.mean(),
                    "cv_std": cv_score.std(),
                    "rmse": root_mean_squared_error(yts, pred),
                    "test_r2": r2_score(yts, pred)
                })
                self.fitted_[mname] = model

            self.Xts_ = Xts
            self.yts_ = yts
            return pd.DataFrame(rows)

        def evaluation_plot(self, model_name):
            if not self.fitted_:
                raise ValueError("Jalankan run_models() terlebih dahulu!")
        
            model = self.fitted_[model_name]
            return PredictionErrorDisplay.from_estimator(model, self.Xts_, self.yts_)

        def inspect(self, model_name, n_repeats=10):
            if not self.fitted_:
                raise ValueError("Jalankan run_models() terlebih dahulu!")
        
            model = self.fitted_[model_name]
            result = permutation_importance(model,  self.Xts_, self.yts_, n_repeats=n_repeats, random_state=self.random_state, n_jobs=-1 )
            r_df = (pd.DataFrame({
                'importance_mean': result.importances_mean,
                'importance_std': result.importances_std
            }, index=self.Xts_.columns).sort_values('importance_mean', ascending=False))
            return r_df.round(4)

    return (RunScenario,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predict spoilage_risk_index (general features vs pre-dispatch features)
    """)


@app.cell
def _(RunScenario, TARGET, df, f_pre, general_features, mo):
    gen_runner = RunScenario(df)
    pre_runner = RunScenario(df)

    res_gen_spl_df = gen_runner.run_models(general_features, TARGET[0])
    res_pre_spl_df = pre_runner.run_models(f_pre, TARGET[0])

    mo.vstack([res_gen_spl_df, res_pre_spl_df])
    return gen_runner, pre_runner


@app.cell
def _(gen_runner, mo, pre_runner):
    plot_gen_spl = gen_runner.evaluation_plot('HistGradBoost')
    plot_pre_spl = pre_runner.evaluation_plot('HistGradBoost')

    mo.hstack([plot_gen_spl.figure_, plot_pre_spl.figure_])


@app.cell
def _(gen_runner, mo, pre_runner):
    res_imp_gen_spl_df = gen_runner.inspect('HistGradBoost')
    res_imp_pre_spl_df = pre_runner.inspect('HistGradBoost')

    mo.vstack([res_imp_gen_spl_df, res_imp_pre_spl_df])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predict food_arrival_temperature (general features vs pre-dispatch features)
    """)


@app.cell
def _(RunScenario, TARGET, df, f_pre, general_features, mo):
    gen_runner_temp = RunScenario(df)
    pre_runner_temp = RunScenario(df)

    res_gen_temp_df = gen_runner_temp.run_models(general_features, TARGET[1])
    res_pre_temp_df = pre_runner_temp.run_models(f_pre, TARGET[1])

    mo.vstack([res_gen_temp_df, res_pre_temp_df])
    return gen_runner_temp, pre_runner_temp


@app.cell
def _(gen_runner_temp, mo, pre_runner_temp):
    plot_gen_temp = gen_runner_temp.evaluation_plot('HistGradBoost')
    plot_pre_temp = pre_runner_temp.evaluation_plot('HistGradBoost')

    mo.hstack([plot_gen_temp.figure_, plot_pre_temp.figure_])


@app.cell
def _(gen_runner_temp, mo, pre_runner_temp):
    res_imp_gen_temp_df = gen_runner_temp.inspect('HistGradBoost')
    res_imp_pre_temp_df = pre_runner_temp.inspect('HistGradBoost')

    mo.vstack([res_imp_gen_temp_df, res_imp_pre_temp_df])


@app.cell
def _(
    ColumnTransformer,
    HistGradientBoostingRegressor,
    Pipeline,
    PredictionErrorDisplay,
    RandomizedSearchCV,
    TargetEncoder,
    median_absolute_error,
    np,
    pd,
    permutation_importance,
    r2_score,
    root_mean_squared_error,
    train_test_split,
):
    def rs_model(df, features, target):
        features = df[features]
        target = df[target]

        hgb = HistGradientBoostingRegressor(early_stopping=True, random_state=42)
        Xtr_rs, Xts_rs, ytr_rs, yts_rs = train_test_split(features, target, test_size=0.2, random_state=42)
        categorical = Xtr_rs.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
        numerical = Xtr_rs.select_dtypes(include=['number']).columns.tolist()
        preprosesor = ColumnTransformer([('cat_cols', TargetEncoder(), categorical),
                                         ('num_cols', 'passthrough', numerical)]) 

        pipe = Pipeline([
            ('prep', preprosesor), 
            ('algo', hgb)
        ])

        hgb_params = {
            'algo__max_iter': np.arange(100, 600, 50),
            'algo__learning_rate': np.geomspace(1e-2, 2e-1, 6),
            'algo__min_samples_leaf': [10, 15, 20, 30, 50],
            'algo__max_leaf_nodes': [15, 23, 31, 45, 63],
            'algo__max_features': [0.5, 0.7, 1.0],
            'algo__l2_regularization': np.concatenate(([0.0], np.geomspace(1e-3, 1e1, 5)))
        }

    
        model = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=hgb_params,
            n_iter=50,             
            cv=3,                  
            scoring='r2',
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        model.fit(Xtr_rs, ytr_rs)

        print("+++"*20)
        print(f"Best Params: {model.best_params_}")
        print(f"Best CV Score: {model.best_score_}")
        print("+++"*20)

        best_pipe = model.best_estimator_
        y_pred = best_pipe.predict(Xts_rs)

        print(f"Test  R2: {r2_score(yts_rs, y_pred):.5f} | RMSE: {root_mean_squared_error(yts_rs, y_pred):.4f} | MEDAE:{median_absolute_error(yts_rs, y_pred):.4f}")

        perm = permutation_importance(
            best_pipe, Xts_rs, yts_rs,
            n_repeats=10,
            random_state=42,
            n_jobs=-1
        )

        result_df = (
            pd.DataFrame({
                'importance_mean': perm.importances_mean,
                'importance_std': perm.importances_std
            }, index=Xts_rs.columns)
            .sort_values('importance_mean', ascending=False)
        )

        disp = PredictionErrorDisplay.from_predictions(yts_rs, y_pred)

        return best_pipe, result_df, disp, Xts_rs, yts_rs

    return (rs_model,)


@app.cell
def _(TARGET, df, f_pre, rs_model):
    best_model_spl, res_rs_spl_df, disp_rs_spl, Xts_spl, yts_spl = rs_model(df, f_pre, TARGET[0])
    res_rs_spl_df    
    return Xts_spl, best_model_spl, disp_rs_spl, yts_spl


@app.cell
def _(disp_rs_spl):
    disp_rs_spl.figure_


@app.cell
def _(Xts_spl, best_model_spl, classification_report, yts_spl):
    y_pre_spl = best_model_spl.predict(Xts_spl)

    is_high_risk_act = yts_spl >= 6
    is_high_risk_pred = y_pre_spl >= 6

    risk_labels = ['low_risk', 'high_risk']
    print(classification_report(is_high_risk_act, is_high_risk_pred, target_names=risk_labels, labels=[False, True]))

    return is_high_risk_act, is_high_risk_pred, risk_labels


@app.cell
def _(confusion_matrix, is_high_risk_act, is_high_risk_pred):
    tn_s, fp_s, fn_s, tp_s = confusion_matrix(is_high_risk_act, is_high_risk_pred).ravel().tolist() 
    print(f"Low risk prediction and low risk actual: {tn_s}")
    print(f"High risk prediction but low risk actual: {fp_s}")
    print(f"Low risk prediction but high risk actual: {fn_s}")
    print(f"High risk and high risk actual: {tp_s}")


@app.cell
def _(
    ConfusionMatrixDisplay,
    is_high_risk_act,
    is_high_risk_pred,
    risk_labels,
):
    disp_cm_spl = ConfusionMatrixDisplay.from_predictions(is_high_risk_act, is_high_risk_pred, display_labels=risk_labels)
    disp_cm_spl.figure_

    return


@app.cell
def _(TARGET, df, f_pre, rs_model):
    best_model_temp, res_rs_temp_df, disp_rs_temp, Xts_temp, yts_temp = rs_model(df, f_pre, TARGET[1])
    res_rs_temp_df 
    return Xts_temp, best_model_temp, disp_rs_temp, yts_temp


@app.cell
def _(disp_rs_temp):
    disp_rs_temp.figure_


@app.cell
def _(Xts_temp, best_model_temp, classification_report, yts_temp):
    y_pred_temp = best_model_temp.predict(Xts_temp)

    is_safe_act = yts_temp >= 60
    is_safe_pred = y_pred_temp >= 60

    print(classification_report(is_safe_act, is_safe_pred, zero_division=0))
    return is_safe_act, is_safe_pred


@app.cell
def _(confusion_matrix, is_safe_act, is_safe_pred):
    tn, fp, fn, tp = confusion_matrix(is_safe_act, is_safe_pred).ravel().tolist() 
    print(f"Not safe prediction and Not safe actual: {tn}")
    print(f"safe prediction but Not safe actual: {fp}")
    print(f"Not safe prediction but safe actual: {fn}")
    print(f"safe prediction and safe actual: {tp}")


@app.cell
def _(ConfusionMatrixDisplay, is_safe_act, is_safe_pred):
    labels = ["Not Safe", "Safe"]
    disp_cm_temp = ConfusionMatrixDisplay.from_predictions(is_safe_act, is_safe_pred, display_labels=labels)
    disp_cm_temp.figure_


@app.cell
def _():
    return


@app.cell
def _(
    HistGradientBoostingRegressor,
    MultiOutputRegressor,
    RandomizedSearchCV,
    TARGET,
    df,
    f_pre,
    np,
    train_test_split,
):
    # def multi_output_hgbr(features, target):
    #     if len(target) <= 0:
    #         raise ValueError("Target must be more than 1")

    X = df[f_pre]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

    mor_hgb_params = {
        'estimator__max_iter': np.arange(100, 600, 50),
        'estimator__learning_rate': np.geomspace(1e-2, 2e-1, 6),
        'estimator__min_samples_leaf': [10, 15, 20, 30, 50],
        'estimator__max_leaf_nodes': [15, 23, 31, 45, 63],
        'estimator__max_features': [0.5, 0.7, 1.0],
        'estimator__l2_regularization': np.concatenate(([0.0], np.geomspace(1e-3, 1e1, 5)))
    }

    hgbr = HistGradientBoostingRegressor(early_stopping=True, random_state=42,)
    mor = MultiOutputRegressor(estimator=hgbr)

    mor_rs_model = RandomizedSearchCV(
        estimator=mor,
        param_distributions=mor_hgb_params,
        n_iter=50,             
        cv=3,                  
        scoring='r2',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    mor_rs_model.fit(X_train, y_train)

    return X_test, X_train, mor_rs_model, y_test, y_train


@app.cell
def _(mor_rs_model):
    print(f"Best Params: {mor_rs_model.best_params_}")
    print(f"Best CV Score: {mor_rs_model.best_score_}")

    return


@app.cell
def _(X_train, mor_rs_model, pd, permutation_importance, y_train):
    best_mor = mor_rs_model.best_estimator_

    res_perm = permutation_importance(
        estimator=best_mor, 
        X=X_train, y=y_train,
        random_state=42,
        n_repeats=20,
        n_jobs=-1
    )

    res_perm_df = pd.DataFrame({
        "importances_mean" : res_perm.importances_mean,
        "importtances_std" : res_perm.importances_std
    }, index=X_train.columns).sort_values(by='importances_mean', ascending=False).round(3)

    res_perm_df
    return (best_mor,)


@app.cell
def _():
    return


@app.cell
def _(
    r2_score,
    root_mean_squared_error,
    y_pred_multi_spl,
    y_pred_multi_temp,
    y_test_spl,
    y_test_temp,
):
    mor_spl_r2 = r2_score(y_test_spl, y_pred_multi_spl)
    mor_spl_rmse = root_mean_squared_error(y_test_spl, y_pred_multi_spl)
    mor_temp_r2 = r2_score(y_test_temp, y_pred_multi_temp)
    mor_temp_rmse = root_mean_squared_error(y_test_temp, y_pred_multi_temp)

    print(f"+++++"*30)
    print(f"R2 spl: {mor_spl_r2} | RMSE spl: {mor_spl_rmse}")
    print(f"+++++"*30)
    print(f"R2 temp: {mor_temp_r2} | RMSE temp: {mor_temp_rmse}")
    print(f"+++++"*30)
    return mor_spl_r2, mor_spl_rmse, mor_temp_r2, mor_temp_rmse


@app.cell
def _(PredictionErrorDisplay, X_test, best_mor, y_test):
    y_pred_multi = best_mor.predict(X_test)
    y_pred_multi_spl = y_pred_multi[:,0]
    y_pred_multi_temp = y_pred_multi[:,1]

    y_test_spl = y_test.iloc[:,0]
    y_test_temp = y_test.iloc[:,1] 


    disp_multi = PredictionErrorDisplay.from_predictions(y_true=y_test_spl, y_pred=y_pred_multi_spl)
    disp_multi.figure_
    return y_pred_multi_spl, y_pred_multi_temp, y_test_spl, y_test_temp


@app.cell
def _(PredictionErrorDisplay, y_pred_multi_temp, y_test_temp):
    disp_multi_temp = PredictionErrorDisplay.from_predictions(y_true=y_test_temp, y_pred=y_pred_multi_temp)
    disp_multi_temp.figure_


@app.cell
def _(df):
    df.protein_type.value_counts()


@app.cell
def _():


    return


app._unparsable_cell(
    r"""
    mo.ui.
    """,
    name="_",
)


@app.cell
def _(mor_rs_model):
    import joblib
    joblib.dump(mor_rs_model.best_estimator_, "mor_hgb_best.joblib", compress=3)
    return (joblib,)


@app.cell
def _(joblib, new):
    loaded_model = joblib.load("mor_hgb_best.joblib")
    y_pred_load = loaded_model.predict(new)
    y_pred_load


@app.cell
def _(df):
    df.estimated_calories_kcal.max()


@app.cell
def _(mo, mor_spl_r2, mor_spl_rmse, mor_temp_r2, mor_temp_rmse, pred_df):
    # Stat Evaluations
    r2_stat_spl = mo.stat(round(mor_spl_r2, 2), caption='R2 | SPL', bordered=True)
    rmse_stat_spl = mo.stat(round(mor_spl_rmse, 2), caption='RMSE | SPL', bordered=True)
    r2_stat_temp = mo.stat(round(mor_temp_r2, 2), caption='R2 | TEMP', bordered=True)
    rmse_stat_temp = mo.stat(round(mor_temp_rmse, 2), caption='RMSE | TEMP', bordered=True)

    # Prediction Results
    spl_pred = mo.stat(round(pred_df.iloc[0,0], 2), caption='Prediction | SPL', bordered=True)
    temp_pred =  mo.stat(round(pred_df.iloc[0,1], 2), caption='Prediction | SPL', bordered=True)


    return (
        r2_stat_spl,
        r2_stat_temp,
        rmse_stat_spl,
        rmse_stat_temp,
        spl_pred,
        temp_pred,
    )


@app.cell
def _(df, mo):
    # cat
    moda = mo.ui.dropdown(df.delivery_transport_mode.value_counts().index, value='Mobil Pickup Termal',label='Moda', full_width=True)
    cluster = mo.ui.dropdown(df.regional_cluster.value_counts().index, value='Jawa Metropolitan',label='Cluster', full_width=True)
    prov = mo.ui.dropdown(df.province.value_counts().index, value='Jawa Barat',label='Province', searchable=True, full_width=True)
    ben = mo.ui.dropdown(df.beneficiary_category.value_counts().index, value='Santri Pondok Pesantren',label='Beneficiary', full_width=True)
    protein = mo.ui.dropdown(df.protein_type.value_counts().index, value='Daging Ayam Broiler',label='Protein', full_width=True)

    # num
    distance = mo.ui.slider(df.delivery_distance_km.min(), df.delivery_distance_km.max(), value=10, show_value=True, label='Distance', full_width=True)
    portion = mo.ui.slider(df.kitchen_daily_capacity_portions.min(), df.kitchen_daily_capacity_portions.max(), value=700, show_value=True, label='Portion', full_width=True)
    calories = mo.ui.slider(df.estimated_calories_kcal.min(), df.estimated_calories_kcal.max(), value=600, show_value=True, label='Calory', full_width=True)
    est_prot = mo.ui.slider(df.estimated_protein_grams.min(), df.estimated_protein_grams.max(), value=20, show_value=True, label='Protein | gram', full_width=True)
    farm_sourch = mo.ui.slider(df.local_farmer_sourcing_pct.min(), df.local_farmer_sourcing_pct.max(), value=50, show_value=True, label='Farmer Sourch Pct', full_width=True)
    raw_ing_cost = mo.ui.slider(df.raw_ingredient_cost_per_portion_idr.min(), df.raw_ingredient_cost_per_portion_idr.max(), value=10000, show_value=True, label='Raw Ingredient Cost', full_width=True)
    return (
        ben,
        calories,
        cluster,
        distance,
        est_prot,
        farm_sourch,
        moda,
        portion,
        protein,
        prov,
        raw_ing_cost,
    )


@app.cell
def _(
    ben,
    calories,
    cluster,
    distance,
    est_prot,
    f_pre,
    farm_sourch,
    moda,
    np,
    pd,
    portion,
    protein,
    prov,
    raw_ing_cost,
):

    # Table Input
    new = pd.DataFrame(data=np.zeros((1, len(f_pre))), columns=f_pre)
    new["delivery_distance_km"] = distance.value
    new["delivery_transport_mode"] = moda.value
    new["regional_cluster"] = cluster.value
    new["province"] = prov.value
    new["kitchen_daily_capacity_portions"] = portion.value
    new["beneficiary_category"] = ben.value
    new["protein_type"] = protein.value
    new["estimated_calories_kcal"] = calories.value
    new["estimated_protein_grams"] = est_prot.value
    new["local_farmer_sourcing_pct"] = farm_sourch.value
    new["raw_ingredient_cost_per_portion_idr"] = raw_ing_cost.value

    new
    return (new,)


@app.cell
def _(TARGET, best_mor, new, pd):
    prediction = best_mor.predict(new)
    pred_df = pd.DataFrame(data=prediction, columns=TARGET)
    pred_df
    return (pred_df,)


@app.cell
def _(
    ben,
    calories,
    cluster,
    distance,
    est_prot,
    farm_sourch,
    mo,
    moda,
    portion,
    protein,
    prov,
    r2_stat_spl,
    r2_stat_temp,
    raw_ing_cost,
    rmse_stat_spl,
    rmse_stat_temp,
    spl_pred,
    temp_pred,
):
    hstack0 = mo.hstack([spl_pred, temp_pred], widths=[.5, .5])
    hstack1 = mo.hstack([r2_stat_spl, rmse_stat_spl, r2_stat_temp, rmse_stat_temp], widths=[.25, .25, .25, .25])
    vstack_num = mo.vstack([distance, portion, calories,est_prot, farm_sourch, raw_ing_cost])
    vstack_cat = mo.vstack([moda, cluster, prov, ben, protein], align='stretch', gap=2)
    hstack2 = mo.hstack([vstack_cat, vstack_num], align='center', justify='center', gap=3)
    vstack = mo.vstack([hstack0, hstack1, hstack2], gap=2)
    vstack


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
