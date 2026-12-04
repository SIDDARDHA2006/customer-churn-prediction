import React, { useState, useEffect } from 'react';
import {
  Sparkles,
  AlertTriangle,
  CheckCircle2,
  TrendingUp,
  TrendingDown,
  RotateCcw,
  Lightbulb,
  ArrowRight,
  Database,
  Check,
} from 'lucide-react';
import { api } from '../services/api';
import { formatCurrency } from '../utils/formatters';

const DEFAULT_CUSTOMER = {
  customerID: 'CUST-DEMO',
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'No',
  Dependents: 'No',
  tenure: 6,
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'Yes',
  StreamingMovies: 'No',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: 79.85,
  TotalCharges: 479.10,
};

export default function PredictionPage() {
  const [formData, setFormData] = useState(DEFAULT_CUSTOMER);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [archetypes, setArchetypes] = useState([]);
  const [savedToDb, setSavedToDb] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.getSampleArchetypes()
      .then((data) => setArchetypes(data || []))
      .catch(() => {});
    runPrediction(DEFAULT_CUSTOMER);
  }, []);

  const handleChange = (field, value) => {
    const updated = { ...formData, [field]: value };
    if (field === 'tenure' || field === 'MonthlyCharges') {
      const t = field === 'tenure' ? Number(value) : Number(formData.tenure);
      const m = field === 'MonthlyCharges' ? Number(value) : Number(formData.MonthlyCharges);
      updated.TotalCharges = Number((t * m).toFixed(2));
    }
    setFormData(updated);
  };

  const runPrediction = async (dataToPredict = formData) => {
    try {
      setLoading(true);
      setError(null);
      setSavedToDb(false);
      const res = await api.predictSingle(dataToPredict);
      setResult(res);
      setSavedToDb(true);
    } catch (err) {
      setError(err.message || 'Inference call failed');
    } finally {
      setLoading(false);
    }
  };

  const handleSelectArchetype = (arch) => {
    const { label, ...fields } = arch;
    setFormData(fields);
    runPrediction(fields);
  };

  const handleReset = () => {
    setFormData(DEFAULT_CUSTOMER);
    runPrediction(DEFAULT_CUSTOMER);
  };

  const riskBadgeStyles = {
    Low: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    Medium: 'bg-amber-50 text-amber-700 border-amber-200',
    High: 'bg-rose-50 text-rose-700 border-rose-200',
    Critical: 'bg-red-100 text-red-800 border-red-300 font-bold',
  };

  return (
    <div className="p-8 space-y-6 max-w-7xl mx-auto">
      {/* Archetype Quick-Load Bar */}
      <div className="p-4 rounded-xl bg-white border border-slate-200 shadow-xs flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Sparkles size={16} className="text-indigo-600" />
          <span className="text-xs font-bold text-slate-700 uppercase tracking-wider">
            Archetype Presets:
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {archetypes.map((arch, idx) => (
            <button
              key={idx}
              onClick={() => handleSelectArchetype(arch)}
              className="px-3 py-1 rounded-md text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 border border-slate-200 transition-colors"
            >
              {arch.label.split('(')[0].trim()}
            </button>
          ))}
          <button
            onClick={handleReset}
            className="px-3 py-1 rounded-md text-xs font-medium text-slate-500 hover:text-slate-800 hover:bg-slate-100 border border-transparent transition-colors flex items-center gap-1"
          >
            <RotateCcw size={11} />
            <span>Reset</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Input Form (7 cols) */}
        <div className="lg:col-span-7">
          <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-5">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div>
                <h3 className="text-sm font-bold text-slate-900 tracking-tight">Customer Input Attributes</h3>
                <p className="text-xs text-slate-500">Simulate changes in customer behavior to calculate real-time churn sensitivity.</p>
              </div>
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">
                ID: {formData.customerID}
              </span>
            </div>

            {/* Demographics */}
            <div className="space-y-2.5">
              <span className="text-[11px] font-bold text-slate-500 uppercase tracking-wider block">
                1. Demographics
              </span>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Gender</label>
                  <select
                    value={formData.gender}
                    onChange={(e) => handleChange('gender', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="Female">Female</option>
                    <option value="Male">Male</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Senior Citizen</label>
                  <select
                    value={formData.SeniorCitizen}
                    onChange={(e) => handleChange('SeniorCitizen', Number(e.target.value))}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value={0}>No (0)</option>
                    <option value={1}>Yes (1)</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Partner</label>
                  <select
                    value={formData.Partner}
                    onChange={(e) => handleChange('Partner', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Dependents</label>
                  <select
                    value={formData.Dependents}
                    onChange={(e) => handleChange('Dependents', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>
              </div>
            </div>

            {/* Account & Billing */}
            <div className="space-y-2.5 pt-3 border-t border-slate-100">
              <span className="text-[11px] font-bold text-slate-500 uppercase tracking-wider block">
                2. Account & Contract Terms
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Contract Type</label>
                  <select
                    value={formData.Contract}
                    onChange={(e) => handleChange('Contract', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="Month-to-month">Month-to-month</option>
                    <option value="One year">One year</option>
                    <option value="Two year">Two year</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Payment Method</label>
                  <select
                    value={formData.PaymentMethod}
                    onChange={(e) => handleChange('PaymentMethod', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="Electronic check">Electronic check</option>
                    <option value="Mailed check">Mailed check</option>
                    <option value="Bank transfer (automatic)">Bank transfer (auto)</option>
                    <option value="Credit card (automatic)">Credit card (auto)</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Paperless Billing</label>
                  <select
                    value={formData.PaperlessBilling}
                    onChange={(e) => handleChange('PaperlessBilling', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="Yes">Yes</option>
                    <option value="No">No</option>
                  </select>
                </div>
              </div>

              {/* Sliders for Tenure & Charges */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2">
                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-500">Tenure</span>
                    <span className="font-mono font-bold text-slate-900">{formData.tenure} mo</span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="72"
                    value={formData.tenure}
                    onChange={(e) => handleChange('tenure', Number(e.target.value))}
                    className="w-full accent-indigo-600 cursor-pointer"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-500">Monthly Bill (₹)</span>
                    <span className="font-mono font-bold text-slate-900">{formatCurrency(formData.MonthlyCharges)}</span>
                  </div>
                  <input
                    type="range"
                    min="18"
                    max="120"
                    step="0.5"
                    value={formData.MonthlyCharges}
                    onChange={(e) => handleChange('MonthlyCharges', Number(e.target.value))}
                    className="w-full accent-indigo-600 cursor-pointer"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-500">Total Spend (₹)</span>
                    <span className="font-mono text-slate-700">{formatCurrency(formData.TotalCharges || 0)}</span>
                  </div>
                  <input
                    type="number"
                    step="1"
                    value={formData.TotalCharges || 0}
                    onChange={(e) => handleChange('TotalCharges', Number(e.target.value))}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1 text-xs text-slate-800 font-mono focus:bg-white focus:border-indigo-600 focus:outline-none"
                  />
                </div>
              </div>
            </div>

            {/* Subscribed Services */}
            <div className="space-y-2.5 pt-3 border-t border-slate-100">
              <span className="text-[11px] font-bold text-slate-500 uppercase tracking-wider block">
                3. Subscribed Digital Services
              </span>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Phone Service</label>
                  <select
                    value={formData.PhoneService}
                    onChange={(e) => handleChange('PhoneService', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="Yes">Yes</option>
                    <option value="No">No</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Multiple Lines</label>
                  <select
                    value={formData.MultipleLines}
                    onChange={(e) => handleChange('MultipleLines', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                    <option value="No phone service">No phone service</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Internet Service</label>
                  <select
                    value={formData.InternetService}
                    onChange={(e) => handleChange('InternetService', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="Fiber optic">Fiber optic</option>
                    <option value="DSL">DSL</option>
                    <option value="No">No Internet</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Online Security</label>
                  <select
                    value={formData.OnlineSecurity}
                    onChange={(e) => handleChange('OnlineSecurity', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Tech Support</label>
                  <select
                    value={formData.TechSupport}
                    onChange={(e) => handleChange('TechSupport', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Device Protection</label>
                  <select
                    value={formData.DeviceProtection}
                    onChange={(e) => handleChange('DeviceProtection', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Online Backup</label>
                  <select
                    value={formData.OnlineBackup}
                    onChange={(e) => handleChange('OnlineBackup', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Streaming TV</label>
                  <select
                    value={formData.StreamingTV}
                    onChange={(e) => handleChange('StreamingTV', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Streaming Movies</label>
                  <select
                    value={formData.StreamingMovies}
                    onChange={(e) => handleChange('StreamingMovies', e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>
              </div>
            </div>

            <div className="pt-2">
              <button
                onClick={() => runPrediction()}
                disabled={loading}
                className="w-full py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white font-semibold text-xs tracking-wide shadow-xs transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
              >
                <Sparkles size={14} />
                <span>{loading ? 'Evaluating Model Prediction...' : 'Predict Customer Churn Probability'}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Right Column: Prediction Results & SHAP Drivers (5 cols) */}
        <div className="lg:col-span-5 space-y-4">
          {error && (
            <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">
              {error}
            </div>
          )}

          {result && (
            <div className="space-y-4">
              {/* Primary Scorecard */}
              <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-4">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                    Predictive Assessment
                  </span>
                  <span
                    className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border uppercase tracking-wider ${
                      riskBadgeStyles[result.risk_level] || riskBadgeStyles.Medium
                    }`}
                  >
                    {result.risk_level} Risk
                  </span>
                </div>

                {/* Churn Prediction Banner */}
                <div
                  className={`p-4 rounded-lg border flex items-center gap-3.5 ${
                    result.churn_prediction === 1
                      ? 'bg-rose-50/70 border-rose-200 text-rose-900'
                      : 'bg-emerald-50/70 border-emerald-200 text-emerald-900'
                  }`}
                >
                  {result.churn_prediction === 1 ? (
                    <AlertTriangle size={24} className="text-rose-600 shrink-0" />
                  ) : (
                    <CheckCircle2 size={24} className="text-emerald-600 shrink-0" />
                  )}
                  <div>
                    <h4 className="text-sm font-bold tracking-tight">
                      {result.churn_prediction === 1 ? 'High Risk of Churn' : 'Customer Likely to Retain'}
                    </h4>
                    <p className="text-xs opacity-80 mt-0.5">
                      {result.churn_prediction === 1
                        ? 'Customer attributes exhibit key churn signals requiring immediate retention outreach.'
                        : 'Customer engagement indicators strongly support long-term loyalty.'}
                    </p>
                  </div>
                </div>

                {/* Probability Bar */}
                <div className="space-y-2">
                  <div className="flex justify-between items-baseline">
                    <span className="text-xs text-slate-500 font-medium">Churn Probability</span>
                    <span className="text-2xl font-bold font-mono" style={{ color: result.risk_color }}>
                      {(result.churn_probability * 100).toFixed(1)}%
                    </span>
                  </div>

                  <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{
                        width: `${Math.max(4, result.churn_probability * 100)}%`,
                        backgroundColor: result.risk_color,
                      }}
                    />
                  </div>

                  <div className="flex justify-between text-[10px] text-slate-400 font-medium">
                    <span>Safe (&lt;25%)</span>
                    <span>Moderate (25-50%)</span>
                    <span>High (50-75%)</span>
                    <span>Critical (&gt;75%)</span>
                  </div>
                </div>

                {/* Assessment Status */}
                {savedToDb && (
                  <div className="pt-2 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-500">
                    <span className="flex items-center gap-1 text-emerald-600 font-medium">
                      <Check size={12} /> Assessment Recorded
                    </span>
                    <span className="font-mono text-slate-600">Confidence: {result.confidence_score}%</span>
                  </div>
                )}
              </div>

              {/* SHAP Decision Drivers */}
              <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-4">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-800 flex items-center gap-1.5">
                    <TrendingUp size={14} className="text-indigo-600" />
                    Key Decision Drivers (SHAP)
                  </h4>
                  <span className="text-[10px] text-slate-400 font-medium">Attribution Impact</span>
                </div>

                {/* Factors Increasing Risk */}
                {result.increasing_risk_factors?.length > 0 && (
                  <div className="space-y-2">
                    <span className="text-[10px] font-bold uppercase tracking-wider text-rose-600">
                      Factors Increasing Churn Risk
                    </span>
                    <div className="space-y-1.5">
                      {result.increasing_risk_factors.map((f, i) => (
                        <div key={i} className="p-2 rounded-lg bg-slate-50 border border-slate-100 text-xs space-y-1">
                          <div className="flex justify-between">
                            <span className="text-slate-700 font-medium">{f.label}</span>
                            <span className="text-rose-600 font-mono font-bold">+{f.shap_value.toFixed(3)}</span>
                          </div>
                          <div className="h-1 w-full bg-slate-200 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-rose-500 rounded-full"
                              style={{ width: `${Math.min(100, Math.abs(f.shap_value) * 120)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Factors Decreasing Risk */}
                {result.decreasing_risk_factors?.length > 0 && (
                  <div className="space-y-2 pt-1">
                    <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-600">
                      Protective Retention Anchors
                    </span>
                    <div className="space-y-1.5">
                      {result.decreasing_risk_factors.map((f, i) => (
                        <div key={i} className="p-2 rounded-lg bg-slate-50 border border-slate-100 text-xs space-y-1">
                          <div className="flex justify-between">
                            <span className="text-slate-700 font-medium">{f.label}</span>
                            <span className="text-emerald-600 font-mono font-bold">{f.shap_value.toFixed(3)}</span>
                          </div>
                          <div className="h-1 w-full bg-slate-200 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-emerald-500 rounded-full"
                              style={{ width: `${Math.min(100, Math.abs(f.shap_value) * 120)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Recommended Retention Playbook */}
              {result.recommended_actions?.length > 0 && (
                <div className="p-6 rounded-xl bg-indigo-50/50 border border-indigo-100 shadow-xs space-y-3">
                  <div className="flex items-center gap-2">
                    <Lightbulb size={16} className="text-amber-500" />
                    <h4 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                      Prescriptive Retention Actions
                    </h4>
                  </div>
                  <ul className="space-y-2">
                    {result.recommended_actions.map((act, i) => (
                      <li key={i} className="p-2.5 rounded-lg bg-white border border-indigo-100 text-xs text-slate-700 flex items-start gap-2 shadow-2xs">
                        <ArrowRight size={13} className="text-indigo-600 shrink-0 mt-0.5" />
                        <span>{act}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
