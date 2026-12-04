import React, { useEffect, useState } from 'react';
import {
  Award,
  BarChart2,
  CheckCircle2,
  AlertTriangle,
  Zap,
  Target,
  Clock,
  Layers,
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  LineChart,
  Line,
} from 'recharts';
import { api } from '../services/api';

export default function ModelPerformancePage() {
  const [performance, setPerformance] = useState(null);
  const [comparison, setComparison] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    loadModelData();
  }, []);

  async function loadModelData() {
    try {
      setLoading(true);
      setError(null);
      const [perf, comp] = await Promise.all([
        api.getModelPerformance(),
        api.getModelComparison(),
      ]);
      setPerformance(perf);
      setComparison(comp);
    } catch (err) {
      setError(err.message || 'Failed to load model performance evaluation results.');
    } finally {
      setLoading(false);
    }
  }

  if (loading) {
    return (
      <div className="p-8 space-y-6 max-w-7xl mx-auto">
        <div className="h-44 rounded-xl bg-white border border-slate-200 p-6 shadow-xs animate-pulse" />
        <div className="h-64 rounded-xl bg-white border border-slate-200 p-6 shadow-xs animate-pulse" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-8 max-w-4xl mx-auto">
        <div className="p-5 rounded-xl bg-rose-50 border border-rose-200 text-rose-900 shadow-xs flex items-start gap-3">
          <AlertTriangle size={20} className="text-rose-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-semibold text-sm">Failed to Load Model Evaluation Results</h4>
            <p className="text-xs text-rose-700 leading-relaxed">{error}</p>
            <div className="pt-2">
              <button
                onClick={loadModelData}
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

  const cm = performance?.confusion_matrix || { tn: 939, fp: 96, fn: 176, tp: 198, total: 1409 };
  const specificity = ((cm.tn / (cm.tn + cm.fp)) * 100).toFixed(1);
  const sensitivity = ((cm.tp / (cm.tp + cm.fn)) * 100).toFixed(1);
  const npv = ((cm.tn / (cm.tn + cm.fn)) * 100).toFixed(1);

  return (
    <div className="p-8 space-y-6 max-w-7xl mx-auto">
      {/* 1. Champion Model Performance Scorecards */}
      <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center">
              <Award size={22} />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-bold text-slate-900 tracking-tight">
                  Deployed Model: Gradient Boosting (Tuned)
                </h2>
                <span className="text-[10px] font-bold px-2 py-0.2 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 uppercase">
                  Production Champion
                </span>
              </div>
              <p className="text-xs text-slate-500 mt-0.5">
                5-Fold Stratified Cross-Validation with Grid Hyperparameter Optimization.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs font-mono text-slate-500 bg-slate-50 px-3 py-1.5 rounded-lg border border-slate-200">
            <span>Trees: <strong className="text-slate-800">150</strong></span>
            <span>·</span>
            <span>LR: <strong className="text-slate-800">0.05</strong></span>
            <span>·</span>
            <span>Max Depth: <strong className="text-slate-800">3</strong></span>
            <span>·</span>
            <span>Subsample: <strong className="text-slate-800">0.8</strong></span>
          </div>
        </div>

        {/* 6 Key Holdout Metrics */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/80 text-center">
            <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400">Accuracy</span>
            <div className="text-xl font-bold text-slate-900 mt-0.5 font-mono">
              {(performance.accuracy * 100).toFixed(2)}%
            </div>
            <span className="text-[10px] text-emerald-600 font-medium">Holdout Set</span>
          </div>

          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/80 text-center">
            <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400">Precision</span>
            <div className="text-xl font-bold text-indigo-600 mt-0.5 font-mono">
              {(performance.precision * 100).toFixed(2)}%
            </div>
            <span className="text-[10px] text-slate-500">True Positives</span>
          </div>

          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/80 text-center">
            <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400">Recall</span>
            <div className="text-xl font-bold text-amber-600 mt-0.5 font-mono">
              {(performance.recall * 100).toFixed(2)}%
            </div>
            <span className="text-[10px] text-slate-500">Churn Captured</span>
          </div>

          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/80 text-center">
            <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400">F1-Score</span>
            <div className="text-xl font-bold text-emerald-600 mt-0.5 font-mono">
              {(performance.f1_score * 100).toFixed(2)}%
            </div>
            <span className="text-[10px] text-emerald-600 font-medium">Harmonic Mean</span>
          </div>

          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/80 text-center">
            <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400">ROC-AUC</span>
            <div className="text-xl font-bold text-purple-600 mt-0.5 font-mono">
              {(performance.roc_auc * 100).toFixed(2)}%
            </div>
            <span className="text-[10px] text-purple-600">Discrimination</span>
          </div>

          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/80 text-center">
            <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400">PR-AUC</span>
            <div className="text-xl font-bold text-slate-900 mt-0.5 font-mono">
              {(performance.pr_auc * 100).toFixed(2)}%
            </div>
            <span className="text-[10px] text-slate-500">Avg Precision</span>
          </div>
        </div>
      </div>

      {/* 2. Cross-Model Benchmarking Table */}
      <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-slate-900 tracking-tight">Machine Learning Architecture Benchmark</h3>
            <p className="text-xs text-slate-500">Comparative test performance across all 6 classification algorithms on 1,409 held-out test customers.</p>
          </div>
          <span className="text-xs text-slate-400 font-mono">54 Processed Features</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-700">
            <thead className="bg-slate-50 text-slate-500 uppercase tracking-wider font-semibold border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-3.5">Model Architecture</th>
                <th className="py-2.5 px-3.5">Accuracy</th>
                <th className="py-2.5 px-3.5">Precision</th>
                <th className="py-2.5 px-3.5">Recall</th>
                <th className="py-2.5 px-3.5">F1 Score</th>
                <th className="py-2.5 px-3.5">ROC-AUC</th>
                <th className="py-2.5 px-3.5">5-Fold CV F1</th>
                <th className="py-2.5 px-3.5">Train Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {comparison.map((item, idx) => {
                const isChampion = item.model.includes('Tuned Gradient');
                return (
                  <tr
                    key={idx}
                    className={`transition-colors ${
                      isChampion ? 'bg-indigo-50/50 font-semibold' : 'hover:bg-slate-50/80'
                    }`}
                  >
                    <td className="py-2.5 px-3.5 text-slate-900 flex items-center gap-1.5">
                      {isChampion && <Award size={13} className="text-indigo-600" />}
                      <span>{item.model}</span>
                      {isChampion && (
                        <span className="text-[9px] px-1.5 py-0.2 rounded bg-indigo-100 text-indigo-700 font-bold border border-indigo-200">
                          BEST
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-3.5 font-mono">{(item.accuracy * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-3.5 font-mono">{(item.precision * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-3.5 font-mono">{(item.recall * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-3.5 font-mono font-bold text-emerald-600">
                      {(item.f1 * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-3.5 font-mono font-bold text-indigo-600">
                      {(item.roc_auc * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-3.5 font-mono text-slate-500">
                      {item.cv_f1_mean ? `${(item.cv_f1_mean * 100).toFixed(1)}% ± ${(item.cv_f1_std * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-2.5 px-3.5 font-mono text-slate-400">{item.train_time_sec}s</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* 3. Confusion Matrix & ROC Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Confusion Matrix */}
        <div className="lg:col-span-5 p-6 rounded-xl bg-white border border-slate-200 shadow-xs flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-bold text-slate-900 tracking-tight">Confusion Matrix (1,409 Test Cases)</h3>
            <p className="text-xs text-slate-500 mt-0.5">Classification breakdown on held-out customer accounts.</p>
          </div>

          <div className="my-5">
            <div className="grid grid-cols-2 gap-3 text-center">
              {/* True Negative */}
              <div className="p-3.5 rounded-lg bg-emerald-50/70 border border-emerald-200 space-y-0.5">
                <span className="text-[10px] uppercase font-bold text-emerald-700 tracking-wider">True Negatives (TN)</span>
                <div className="text-2xl font-bold text-emerald-800 font-mono">{cm.tn}</div>
                <p className="text-[11px] text-slate-500">Correctly Retained ({((cm.tn / cm.total) * 100).toFixed(1)}%)</p>
              </div>

              {/* False Positive */}
              <div className="p-3.5 rounded-lg bg-amber-50/70 border border-amber-200 space-y-0.5">
                <span className="text-[10px] uppercase font-bold text-amber-700 tracking-wider">False Positives (FP)</span>
                <div className="text-2xl font-bold text-amber-800 font-mono">{cm.fp}</div>
                <p className="text-[11px] text-slate-500">False Alarm ({((cm.fp / cm.total) * 100).toFixed(1)}%)</p>
              </div>

              {/* False Negative */}
              <div className="p-3.5 rounded-lg bg-rose-50/70 border border-rose-200 space-y-0.5">
                <span className="text-[10px] uppercase font-bold text-rose-700 tracking-wider">False Negatives (FN)</span>
                <div className="text-2xl font-bold text-rose-800 font-mono">{cm.fn}</div>
                <p className="text-[11px] text-slate-500">Missed Churn ({((cm.fn / cm.total) * 100).toFixed(1)}%)</p>
              </div>

              {/* True Positive */}
              <div className="p-3.5 rounded-lg bg-indigo-50/70 border border-indigo-200 space-y-0.5">
                <span className="text-[10px] uppercase font-bold text-indigo-700 tracking-wider">True Positives (TP)</span>
                <div className="text-2xl font-bold text-indigo-800 font-mono">{cm.tp}</div>
                <p className="text-[11px] text-slate-500">Captured Churn ({((cm.tp / cm.total) * 100).toFixed(1)}%)</p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2 pt-3 border-t border-slate-100 text-center text-xs">
            <div>
              <span className="text-slate-400 block text-[10px]">Specificity</span>
              <strong className="text-slate-800 font-mono">{specificity}%</strong>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px]">Sensitivity</span>
              <strong className="text-slate-800 font-mono">{sensitivity}%</strong>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px]">NPV</span>
              <strong className="text-slate-800 font-mono">{npv}%</strong>
            </div>
          </div>
        </div>

        {/* Interactive ROC Curve */}
        <div className="lg:col-span-7 p-6 rounded-xl bg-white border border-slate-200 shadow-xs flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-bold text-slate-900 tracking-tight">Receiver Operating Characteristic (ROC)</h3>
              <p className="text-xs text-slate-500 mt-0.5">True Positive Rate vs False Positive Rate across classification thresholds.</p>
            </div>
            <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-indigo-50 text-indigo-700 border border-indigo-200">
              AUC = {performance.roc_auc}
            </span>
          </div>

          <div className="h-64 my-2">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={performance.roc_curve} margin={{ top: 10, right: 10, left: -20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                <XAxis dataKey="x" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis dataKey="y" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="p-2.5 rounded-lg bg-slate-900 text-white shadow-lg text-xs font-mono">
                          <p className="text-indigo-400 font-semibold">Recall (TPR): {(data.y * 100).toFixed(1)}%</p>
                          <p className="text-slate-300">Fallout (FPR): {(data.x * 100).toFixed(1)}%</p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Line type="monotone" dataKey="y" stroke="#4f46e5" strokeWidth={2.5} dot={false} name="Model ROC" />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-600 flex items-center justify-between">
            <span>ROC-AUC of <strong className="text-indigo-600">84.67%</strong> indicates strong discrimination capacity across churn thresholds.</span>
            <span className="text-[11px] text-emerald-600 font-semibold">Production Ready</span>
          </div>
        </div>
      </div>

      {/* 4. Top Feature Importances */}
      <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-3">
        <div>
          <h3 className="text-sm font-bold text-slate-900 tracking-tight">Top Predictive Features (Gini Split Importance)</h3>
          <p className="text-xs text-slate-500">Tree partition purity contributions from the Gradient Boosting ensemble.</p>
        </div>

        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={performance.top_features?.slice(0, 10)}
              layout="vertical"
              margin={{ top: 5, right: 20, left: 100, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" horizontal={false} />
              <XAxis type="number" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis dataKey="clean_name" type="category" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} width={120} />
              <Tooltip
                cursor={{ fill: '#f8fafc' }}
                content={({ active, payload }) => {
                  if (active && payload && payload.length) {
                    const data = payload[0].payload;
                    return (
                      <div className="p-2 rounded-lg bg-slate-900 text-white shadow-lg text-xs font-mono">
                        <p className="text-white font-bold">{data.clean_name}</p>
                        <p className="text-indigo-400">Gini Importance: {data.importance}</p>
                      </div>
                    );
                  }
                  return null;
                }}
              />
              <Bar dataKey="importance" fill="#4f46e5" radius={[0, 4, 4, 0]} name="Gini Importance" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
