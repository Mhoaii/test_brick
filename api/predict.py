from flask import Flask, request, jsonify
import os, requests, joblib, traceback
import pandas as pd

app = Flask(__name__)

FILE_ID = "1yEKmWJqndBywaokpfi_04oAgZ4uYKxk8"   # <-- id của bạn
MODEL_PATH = "/tmp/ucs_xgb.joblib"


def download_file_from_google_drive(file_id, destination):
    """Tải file từ Google Drive (kể cả file to cần confirm)."""
    URL = "https://docs.google.com/uc?export=download"

    session = requests.Session()
    response = session.get(URL, params={"id": file_id}, stream=True)
    token = _get_confirm_token(response)

    if token:
        params = {"id": file_id, "confirm": token}
        response = session.get(URL, params=params, stream=True)

    _save_response_content(response, destination)


def _get_confirm_token(response):
    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            return value
    return None


def _save_response_content(response, destination, chunk_size=32768):
    with open(destination, "wb") as f:
        for chunk in response.iter_content(chunk_size):
            if chunk:
                f.write(chunk)


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        download_file_from_google_drive(FILE_ID, MODEL_PATH)
    return joblib.load(MODEL_PATH)


# ====== phần build_features_from_inputs giống bản mình gửi trước ======
CHEM_FA = {
    'SiO2': 0.4508, 'Al2O3': 0.2091, 'Fe2O3': 0.0624, 'CaO': 0.0099,
    'K2O': 0.0398, 'LOI': 0.1824, 'SO3': 0.0026, 'Na2O': 0.0016
}
CHEM_RM = {
    'SiO2': 0.0437, 'Al2O3': 0.1141, 'Fe2O3': 0.5317, 'CaO': 0.0304,
    'K2O': 0.0002, 'LOI': 0.1547, 'SO3': 0.0, 'Na2O': 0.0019
}
CHEM_MK = {
    'SiO2': 0.5152, 'Al2O3': 0.4018, 'Fe2O3': 0.0123, 'CaO': 0.020,
    'K2O': 0.0053, 'LOI': 0.0, 'SO3': 0.0006, 'Na2O': 0.0008
}

def build_features_from_inputs(form_data: dict):
    g_tro_bay = float(form_data.get("g_tro_bay", 0))
    g_bun_do = float(form_data.get("g_bun_do", 0))
    g_metakaolin = float(form_data.get("g_metakaolin", 0))
    g_thuy_tinh_long = float(form_data.get("g_thuy_tinh_long", 0))
    g_nuoc_them = float(form_data.get("g_nuoc_them", 0))
    g_naoh_solid = float(form_data.get("g_naoh_solid", 0))
    mol_naoh = float(form_data.get("mol_naoh", 0))
    sc_time = float(form_data.get("sc_time", 28))

    g_solid_total = g_tro_bay + g_bun_do + g_metakaolin
    if g_solid_total == 0:
        g_solid_total = 1e-9

    def calc_weighted_chem(oxide: str):
        g_from_fa = g_tro_bay * CHEM_FA.get(oxide, 0)
        g_from_rm = g_bun_do * CHEM_RM.get(oxide, 0)
        g_from_mk = g_metakaolin * CHEM_MK.get(oxide, 0)
        g_total_oxide = g_from_fa + g_from_rm + g_from_mk
        return (g_total_oxide / g_solid_total) * 100

    input_SiO2 = calc_weighted_chem('SiO2')
    input_Al2O3 = calc_weighted_chem('Al2O3')
    input_Fe2O3 = calc_weighted_chem('Fe2O3')
    input_CaO = calc_weighted_chem('CaO')
    input_K2O = calc_weighted_chem('K2O')
    input_SO3 = calc_weighted_chem('SO3')
    input_LOI = calc_weighted_chem('LOI')

    if g_tro_bay == 0:
        input_NaOH_FA = 0
        input_Alkaline_FA = 0
        input_EW_FA = 0
    else:
        input_NaOH_FA = g_naoh_solid / g_tro_bay
        input_Alkaline_FA = g_thuy_tinh_long / g_tro_bay
        input_EW_FA = g_nuoc_them / g_tro_bay

    input_FG_FA = 0.0
    input_CG_FA = 0.0
    input_NaOH_mole = mol_naoh
    input_SP_FA = 0.0

    input_HTC_time = 0.0
    input_HT = 24.0
    input_SC_time = sc_time

    feature_columns = [
        'SiO2', 'Al2O3', 'Fe2O3', 'CaO', 'K2O', 'SO3', 'LOI',
        'FG/FA', 'CG/FA',
        'NaOH mole', 'NaOH/FA', 'Alkaline/FA', 'SP/FA', 'EW/FA',
        'HTC time', 'HT', 'SC time'
    ]

    df = pd.DataFrame([[
        input_SiO2, input_Al2O3, input_Fe2O3, input_CaO, input_K2O,
        input_SO3, input_LOI,
        input_FG_FA, input_CG_FA,
        input_NaOH_mole, input_NaOH_FA, input_Alkaline_FA, input_SP_FA,
        input_EW_FA,
        input_HTC_time, input_HT, input_SC_time
    ]], columns=feature_columns)

    return df


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.form if request.form else request.json
        feats = build_features_from_inputs(data)
        model = ensure_model()
        y_pred = model.predict(feats)
        return jsonify({"success": True, "prediction": float(y_pred[0])})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500
