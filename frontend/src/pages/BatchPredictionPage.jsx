import React, { useState, useEffect, useRef } from 'react';
import {
  Users,
  Download,
  Filter,
  Search,
  AlertTriangle,
  CheckCircle2,
  UploadCloud,
  RotateCcw,
  FileText,
  Check,
  IndianRupee,
} from 'lucide-react';
import { api } from '../services/api';
import { formatCurrency, formatCompactCurrency, formatPercent } from '../utils/formatters';

export default function BatchPredictionPage() {
  const [batchResult, setBatchResult] = useState(null);
  const [customerMeta, setCustomerMeta] = useState({});
  const [loading, setLoading] = useState(false);
  const [riskFilter, setRiskFilter] = useState('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [uploadMessage, setUploadMessage] = useState(null);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    loadDefaultCohort();
  }, []);

  async function loadDefaultCohort() {
    try {
      setLoading(true);
      setError(null);
      setUploadMessage(null);
      const data = await api.getDatasetSamples(25);
      const meta = {};
      data.forEach((c) => {
        meta[c.customerID] = c;
      });
      setCustomerMeta(meta);
      const res = await api.predictBatch(data);
      setBatchResult(res);
    } catch (err) {
      setError(err.message || 'Failed to score sample cohort');
    } finally {
      setLoading(false);
    }
  }

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = async (evt) => {
      try {
        setLoading(true);
        setError(null);
        const text = evt.target?.result;
        const lines = text.split('\n').filter((l) => l.trim().length > 0);
        if (lines.length < 2) {
          throw new Error('CSV must contain a header row and at least one customer record.');
        }

        const headers = lines[0].split(',').map((h) => h.trim().replace(/^["']|["']$/g, ''));
        const parsedCustomers = [];
        const meta = {};

        for (let i = 1; i < lines.length && i <= 500; i++) {
          const vals = lines[i].split(',').map((v) => v.trim().replace(/^["']|["']$/g, ''));
          const row = {};
          headers.forEach((h, idx) => {
            row[h] = vals[idx] !== undefined ? vals[idx] : '';
          });

          // Ensure types
          if (row.tenure !== undefined) row.tenure = Number(row.tenure) || 0;
          if (row.MonthlyCharges !== undefined) row.MonthlyCharges = Number(row.MonthlyCharges) || 0;
          if (row.TotalCharges !== undefined) row.TotalCharges = Number(row.TotalCharges) || (row.tenure * row.MonthlyCharges);
          if (row.SeniorCitizen !== undefined) row.SeniorCitizen = Number(row.SeniorCitizen) || 0;

          parsedCustomers.push(row);
          if (row.customerID) {
            meta[row.customerID] = row;
          }
        }

        setCustomerMeta(meta);
        const res = await api.predictBatch(parsedCustomers);
        setBatchResult(res);
        setUploadMessage(`Successfully parsed and scored ${parsedCustomers.length} customer records from CSV.`);
      } catch (err) {
        setError(err.message || 'Failed to process CSV file');
      } finally {
        setLoading(false);
        if (fileInputRef.current) fileInputRef.current.value = '';
      }
    };
    reader.readAsText(file);
  };

  const handleExportCSV = () => {
    if (!batchResult?.predictions?.length) return;

    const headers = [
      'CustomerID',
      'MonthlyCharges_INR',
      'Prediction',
      'ChurnProbability',
      'RiskLevel',
      'ConfidenceScore',
      'PrimaryDriver',
      'RecommendedAction',
    ];

    const rows = batchResult.predictions.map((p) => [
      p.customerID,
      customerMeta[p.customerID]?.MonthlyCharges || '',
      p.churn_label,
      (p.churn_probability * 100).toFixed(1) + '%',
      p.risk_level,
      p.confidence_score + '%',
      `"${p.increasing_risk_factors[0]?.label || 'Tenure Anchor'}"`,
      `"${p.recommended_actions[0] || 'Standard maintenance'}"`,
    ]);

    const csvContent =
      'data:text/csv;charset=utf-8,' +
      [headers.join(','), ...rows.map((e) => e.join(','))].join('\n');

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `retainiq_batch_predictions_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const filteredPredictions = (batchResult?.predictions || []).filter((p) => {
    const matchesRisk = riskFilter === 'ALL' || p.risk_level.toUpperCase() === riskFilter;
    const matchesSearch =
      searchQuery === '' ||
      p.customerID.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesRisk && matchesSearch;
  });

  const totalAtRiskRevenue = (batchResult?.predictions || [])
    .filter((p) => p.churn_prediction === 1)
    .reduce((sum, p) => sum + (Number(customerMeta[p.customerID]?.MonthlyCharges) || 0), 0);

  const riskBadgeStyles = {
    Low: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    Medium: 'bg-amber-50 text-amber-700 border-amber-200',
    High: 'bg-rose-50 text-rose-700 border-rose-200',
    Critical: 'bg-red-100 text-red-800 border-red-300 font-bold',
  };

  return (
    <div className="p-8 space-y-6 max-w-7xl mx-auto">
      {/* Header Actions Card */}
      <div className="p-5 rounded-xl bg-white border border-slate-200 shadow-xs flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center">
            <Users size={18} />
          </div>
          <div>
            <h3 className="text-sm font-bold text-slate-900 tracking-tight">Batch Portfolio Risk Scoring</h3>
            <p className="text-xs text-slate-500">Score customer lists via CSV or sample cohort with SHAP attribution.</p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          {/* Hidden File Input */}
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileUpload}
            accept=".csv"
            className="hidden"
          />

          <button
            onClick={() => fileInputRef.current?.click()}
            className="px-3.5 py-1.5 rounded-lg bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 text-xs font-semibold shadow-2xs flex items-center gap-1.5 transition-colors"
          >
            <UploadCloud size={14} className="text-slate-500" />
            <span>Upload CSV</span>
          </button>

          <button
            onClick={loadDefaultCohort}
            disabled={loading}
            className="px-3.5 py-1.5 rounded-lg bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 text-xs font-semibold shadow-2xs flex items-center gap-1.5 transition-colors disabled:opacity-50"
          >
            <RotateCcw size={13} className={loading ? 'animate-spin text-indigo-600' : 'text-slate-500'} />
            <span>Sample Cohort (25)</span>
          </button>

          <button
            onClick={handleExportCSV}
            disabled={!batchResult?.predictions?.length}
            className="px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold shadow-xs flex items-center gap-1.5 transition-colors disabled:opacity-50"
          >
            <Download size={13} />
            <span>Export CSV</span>
          </button>
        </div>
      </div>

      {uploadMessage && (
        <div className="p-3.5 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs flex items-center gap-2">
          <Check size={14} className="text-emerald-600 shrink-0" />
          <span>{uploadMessage}</span>
        </div>
      )}

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">
          {error}
        </div>
      )}

      {/* Aggregate Metrics */}
      {batchResult?.summary && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="p-4 rounded-xl bg-white border border-slate-200 shadow-xs">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Total Scored</span>
            <div className="text-2xl font-bold text-slate-900 mt-1 font-mono">
              {batchResult.summary.total_records}
            </div>
            <span className="text-[11px] text-slate-500">customer accounts</span>
          </div>

          <div className="p-4 rounded-xl bg-white border border-slate-200 shadow-xs">
            <span className="text-[10px] font-bold uppercase tracking-wider text-rose-600">Predicted Churn</span>
            <div className="text-2xl font-bold text-rose-600 mt-1 font-mono">
              {batchResult.summary.predicted_churn_count}
              <span className="text-xs font-normal text-slate-400 ml-1.5">
                ({((batchResult.summary.predicted_churn_count / batchResult.summary.total_records) * 100).toFixed(1)}%)
              </span>
            </div>
            <span className="text-[11px] text-slate-500">at-risk accounts</span>
          </div>

          <div className="p-4 rounded-xl bg-white border border-slate-200 shadow-xs">
            <span className="text-[10px] font-bold uppercase tracking-wider text-rose-600">At-Risk Monthly Billing</span>
            <div className="text-2xl font-bold text-rose-600 mt-1 font-mono">
              {totalAtRiskRevenue > 0 ? formatCompactCurrency(totalAtRiskRevenue) : '—'}
            </div>
            <span className="text-[11px] text-slate-500">potential monthly revenue loss</span>
          </div>

          <div className="p-4 rounded-xl bg-white border border-slate-200 shadow-xs">
            <span className="text-[10px] font-bold uppercase tracking-wider text-amber-600">High / Critical Risk</span>
            <div className="text-2xl font-bold text-amber-600 mt-1 font-mono">
              {batchResult.summary.high_risk_count}
            </div>
            <span className="text-[11px] text-slate-500">requiring intervention</span>
          </div>
        </div>
      )}

      {/* Filter and Search Bar */}
      <div className="p-3.5 rounded-xl bg-white border border-slate-200 shadow-xs flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 w-full sm:w-72">
          <Search size={15} className="text-slate-400 shrink-0" />
          <input
            type="text"
            placeholder="Search by Customer ID..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full bg-slate-50 border border-slate-200 rounded-md px-2.5 py-1.5 text-xs text-slate-800 focus:bg-white focus:border-indigo-600 focus:outline-none"
          />
        </div>

        <div className="flex items-center gap-1.5">
          <Filter size={13} className="text-slate-400 mr-1" />
          <span className="text-xs text-slate-500 font-medium mr-1">Tier:</span>
          {['ALL', 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map((tier) => (
            <button
              key={tier}
              onClick={() => setRiskFilter(tier)}
              className={`px-2.5 py-1 rounded-md text-[11px] font-semibold transition-colors ${
                riskFilter === tier
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
              }`}
            >
              {tier}
            </button>
          ))}
        </div>
      </div>

      {/* Table */}
      <div className="rounded-xl bg-white border border-slate-200 shadow-xs overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-700">
            <thead className="bg-slate-50 text-slate-500 uppercase tracking-wider font-semibold border-b border-slate-200">
              <tr>
                <th className="py-3 px-4">Customer ID</th>
                <th className="py-3 px-4">Monthly Bill</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Probability</th>
                <th className="py-3 px-4">Risk Tier</th>
                <th className="py-3 px-4">Primary Churn Driver</th>
                <th className="py-3 px-4">Recommended Retention Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredPredictions.map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-50/80 transition-colors">
                  <td className="py-3 px-4 font-mono font-medium text-slate-900">
                    {row.customerID}
                  </td>
                  <td className="py-3 px-4 font-mono font-semibold text-slate-800">
                    {customerMeta[row.customerID]?.MonthlyCharges
                      ? formatCurrency(customerMeta[row.customerID].MonthlyCharges)
                      : '—'}
                  </td>
                  <td className="py-3 px-4">
                    <span
                      className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full font-semibold text-[10px] ${
                        row.churn_prediction === 1
                          ? 'bg-rose-50 text-rose-700 border border-rose-200'
                          : 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                      }`}
                    >
                      {row.churn_prediction === 1 ? (
                        <AlertTriangle size={11} />
                      ) : (
                        <CheckCircle2 size={11} />
                      )}
                      {row.churn_label}
                    </span>
                  </td>
                  <td className="py-3 px-4">
                    <div className="flex items-center gap-2">
                      <span className="font-mono font-bold text-slate-900">
                        {(row.churn_probability * 100).toFixed(1)}%
                      </span>
                      <div className="w-16 h-1.5 bg-slate-100 rounded-full overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${row.churn_probability * 100}%`,
                            backgroundColor: row.risk_color,
                          }}
                        />
                      </div>
                    </div>
                  </td>
                  <td className="py-3 px-4">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border uppercase ${
                        riskBadgeStyles[row.risk_level] || riskBadgeStyles.Medium
                      }`}
                    >
                      {row.risk_level}
                    </span>
                  </td>
                  <td className="py-3 px-4 font-medium text-slate-800">
                    {row.increasing_risk_factors[0]?.label || 'Tenure Loyalty'}
                  </td>
                  <td className="py-3 px-4 text-slate-500 max-w-xs truncate" title={row.recommended_actions[0]}>
                    {row.recommended_actions[0] || 'Standard maintenance'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
