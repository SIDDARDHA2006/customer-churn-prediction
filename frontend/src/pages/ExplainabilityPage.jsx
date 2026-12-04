import React, { useEffect, useState } from 'react';
import {
  BrainCircuit,
  Info,
  TrendingUp,
  TrendingDown,
  ShieldCheck,
  CheckCircle2,
  AlertTriangle,
  Lightbulb,
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { api } from '../services/api';

export default function ExplainabilityPage() {
  const [shapData, setShapData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    loadShapData();
  }, []);

  async function loadShapData() {
    try {
      setLoading(true);
      setError(null);
      const data = await api.getShapGlobal();
      setShapData(data || []);
    } catch (err) {
      setError(err.message || 'Failed to load SHAP explainability insights.');
    } finally {
      setLoading(false);
    }
  }

  if (loading) {
    return (
      <div className="p-8 space-y-6 max-w-7xl mx-auto">
        <div className="h-36 rounded-xl bg-white border border-slate-200 p-6 shadow-xs animate-pulse" />
        <div className="h-72 rounded-xl bg-white border border-slate-200 p-6 shadow-xs animate-pulse" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-8 max-w-4xl mx-auto">
        <div className="p-5 rounded-xl bg-rose-50 border border-rose-200 text-rose-900 shadow-xs flex items-start gap-3">
          <AlertTriangle size={20} className="text-rose-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-semibold text-sm">Failed to Load SHAP Explainability Data</h4>
            <p className="text-xs text-rose-700 leading-relaxed">{error}</p>
            <div className="pt-2">
              <button
                onClick={loadShapData}
                className="px-3.5 py-1.5 rounded-md bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold shadow-xs transition-colors"
              >
                Retry
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="p-8 space-y-6 max-w-7xl mx-auto">
      {/* Overview Banner */}
      <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-3">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center">
            <BrainCircuit size={22} />
          </div>
          <div>
            <h2 className="text-sm font-bold text-slate-900 tracking-tight">
              SHAP Explainability Architecture
            </h2>
            <p className="text-xs text-slate-500">
              Game-theoretic Shapley Additive exPlanations for transparent, audited algorithmic decisions.
            </p>
          </div>
        </div>

        <p className="text-xs text-slate-600 leading-relaxed max-w-4xl pt-1">
          Unlike black-box models, SHAP computes the exact marginal contribution of each customer feature to the final churn probability. Positive SHAP values indicate attributes that push the customer toward leaving (churn risk drivers), while negative values act as protective retention anchors keeping the customer with the company.
        </p>
      </div>

      {/* Global SHAP Importance Chart */}
      <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-3">
        <div>
          <h3 className="text-sm font-bold text-slate-900 tracking-tight">Global Feature Attribution (Mean |SHAP| Impact)</h3>
          <p className="text-xs text-slate-500">Average absolute magnitude of feature impact across the entire customer cohort.</p>
        </div>

        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={shapData.slice(0, 10)}
              layout="vertical"
              margin={{ top: 5, right: 20, left: 130, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" horizontal={false} />
              <XAxis type="number" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis dataKey="clean_name" type="category" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} width={140} />
              <Tooltip
                cursor={{ fill: '#f8fafc' }}
                content={({ active, payload }) => {
                  if (active && payload && payload.length) {
                    const data = payload[0].payload;
                    return (
                      <div className="p-2.5 rounded-lg bg-slate-900 text-white shadow-lg text-xs font-mono">
                        <p className="text-white font-bold">{data.clean_name}</p>
                        <p className="text-indigo-400">Mean |SHAP| Impact: {data.mean_abs_shap}</p>
                      </div>
                    );
                  }
                  return null;
                }}
              />
              <Bar dataKey="mean_abs_shap" fill="#4f46e5" radius={[0, 4, 4, 0]} name="Mean |SHAP|" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Visual Artifacts Gallery */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* SHAP Summary Beeswarm */}
        <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-bold text-slate-900 tracking-tight">SHAP Global Beeswarm Summary</h3>
              <p className="text-xs text-slate-500">Point color represents feature value (Red = High, Blue = Low). Horizontal offset shows churn impact.</p>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">Plot 15</span>
          </div>

          <div className="rounded-lg overflow-hidden border border-slate-200 bg-slate-50 p-2 flex items-center justify-center">
            <img
              src="/static/figures/15_shap_summary.png"
              alt="SHAP Beeswarm Summary Plot"
              className="max-h-80 w-auto object-contain rounded transition-transform hover:scale-102"
              onError={(e) => {
                e.currentTarget.src = 'http://127.0.0.1:8001/static/figures/15_shap_summary.png';
              }}
            />
          </div>

          <p className="text-[11px] text-slate-500 leading-normal">
            <strong>Key Insight:</strong> Month-to-month contracts (red dots on right) push churn risk heavily positive, while high customer tenure strongly anchors accounts into retention (blue dots on left).
          </p>
        </div>

        {/* Global Bar Plot */}
        <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-bold text-slate-900 tracking-tight">Top Churn Drivers Ranking</h3>
              <p className="text-xs text-slate-500">Absolute magnitude hierarchy of the primary determinants influencing retention.</p>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">Plot 16</span>
          </div>

          <div className="rounded-lg overflow-hidden border border-slate-200 bg-slate-50 p-2 flex items-center justify-center">
            <img
              src="/static/figures/16_shap_importance.png"
              alt="SHAP Importance Bar Plot"
              className="max-h-80 w-auto object-contain rounded transition-transform hover:scale-102"
              onError={(e) => {
                e.currentTarget.src = 'http://127.0.0.1:8001/static/figures/16_shap_importance.png';
              }}
            />
          </div>

          <p className="text-[11px] text-slate-500 leading-normal">
            <strong>Key Insight:</strong> Contract term structure, customer tenure, monthly charges, and fiber optic internet constitute the foundational 4 pillars of churn risk in the portfolio.
          </p>
        </div>
      </div>
    </div>
  );
}
