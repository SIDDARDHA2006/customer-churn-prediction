import React, { useEffect, useState } from 'react';
import {
  Users,
  UserX,
  UserCheck,
  TrendingDown,
  DollarSign,
  Clock,
  ShieldCheck,
  AlertTriangle,
  Activity,
} from 'lucide-react';
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  AreaChart,
  Area,
} from 'recharts';
import { api } from '../services/api';
import { formatCurrency, formatCompactCurrency, formatNumber } from '../utils/formatters';

const PALETTE = {
  retained: '#10b981', // emerald
  churned: '#ef4444',  // rose-red
  indigo: '#4f46e5',
  blue: '#2563eb',
  amber: '#f59e0b',
  slate: '#64748b',
};

export default function DashboardPage() {
  const [overview, setOverview] = useState(null);
  const [breakdown, setBreakdown] = useState(null);
  const [recentPredictions, setRecentPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    loadDashboardData();
  }, []);

  async function loadDashboardData() {
    try {
      setLoading(true);
      setError(null);
      const [ov, bd, recents] = await Promise.all([
        api.getOverview(),
        api.getBreakdown(),
        api.getRecentPredictions(6).catch(() => []),
      ]);
      setOverview(ov);
      setBreakdown(bd);
      setRecentPredictions(recents || []);
    } catch (err) {
      setError(err.message || 'Failed to load analytics data');
    } finally {
      setLoading(false);
    }
  }

  if (loading) {
    return (
      <div className="p-8 space-y-6 max-w-7xl mx-auto">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-28 rounded-xl bg-white border border-slate-200 p-5 shadow-xs animate-pulse">
              <div className="h-3 w-24 bg-slate-200 rounded mb-4" />
              <div className="h-7 w-32 bg-slate-200 rounded" />
            </div>
          ))}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-5 h-80 rounded-xl bg-white border border-slate-200 p-6 shadow-xs animate-pulse" />
          <div className="lg:col-span-7 h-80 rounded-xl bg-white border border-slate-200 p-6 shadow-xs animate-pulse" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-8 max-w-4xl mx-auto">
        <div className="p-5 rounded-xl bg-rose-50 border border-rose-200 text-rose-900 flex items-start gap-3 shadow-xs">
          <AlertTriangle size={20} className="shrink-0 text-rose-600 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-semibold text-sm">Unable to Load Analytics Data</h4>
            <p className="text-xs text-rose-700 leading-relaxed">{error}</p>
            <div className="pt-2">
              <button
                onClick={loadDashboardData}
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

  const churnPieData = [
    { name: 'Retained Customers', value: overview?.retained_customers || 0, color: PALETTE.retained },
    { name: 'Churned Customers', value: overview?.churned_customers || 0, color: PALETTE.churned },
  ];

  return (
    <div className="p-8 space-y-6 max-w-7xl mx-auto">
      {/* 1. Executive Metric Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Total Customers */}
        <div className="p-5 rounded-xl bg-white border border-slate-200 shadow-xs hover:border-slate-300 transition-all">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-[11px] font-bold uppercase tracking-wider">Total Customers</span>
            <div className="w-8 h-8 rounded-md bg-slate-100 text-slate-700 flex items-center justify-center">
              <Users size={16} />
            </div>
          </div>
          <div className="mt-2.5">
            <div className="text-2xl font-bold text-slate-900 tracking-tight">
              {formatNumber(overview?.total_customers)}
            </div>
            <p className="text-xs text-slate-500 mt-1 flex items-center gap-1 font-medium">
              <span className="text-emerald-600 font-semibold">100%</span> active monitored accounts
            </p>
          </div>
        </div>

        {/* Overall Churn Rate */}
        <div className="p-5 rounded-xl bg-white border border-slate-200 shadow-xs hover:border-slate-300 transition-all">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-[11px] font-bold uppercase tracking-wider">Overall Churn Rate</span>
            <div className="w-8 h-8 rounded-md bg-rose-50 text-rose-600 flex items-center justify-center">
              <TrendingDown size={16} />
            </div>
          </div>
          <div className="mt-2.5">
            <div className="text-2xl font-bold text-rose-600 tracking-tight">
              {overview?.churn_rate}%
            </div>
            <p className="text-xs text-slate-500 mt-1 flex items-center gap-1">
              <span className="font-semibold text-rose-600">{formatNumber(overview?.churned_customers)}</span> churned accounts
            </p>
          </div>
        </div>

        {/* Retention Rate */}
        <div className="p-5 rounded-xl bg-white border border-slate-200 shadow-xs hover:border-slate-300 transition-all">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-[11px] font-bold uppercase tracking-wider">Customer Retention</span>
            <div className="w-8 h-8 rounded-md bg-emerald-50 text-emerald-600 flex items-center justify-center">
              <UserCheck size={16} />
            </div>
          </div>
          <div className="mt-2.5">
            <div className="text-2xl font-bold text-emerald-600 tracking-tight">
              {overview?.retention_rate}%
            </div>
            <p className="text-xs text-slate-500 mt-1 flex items-center gap-1">
              <span className="font-semibold text-emerald-600">{formatNumber(overview?.retained_customers)}</span> retained accounts
            </p>
          </div>
        </div>

        {/* Total Revenue & Avg Monthly Charges in INR */}
        <div className="p-5 rounded-xl bg-white border border-slate-200 shadow-xs hover:border-slate-300 transition-all">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-[11px] font-bold uppercase tracking-wider">Portfolio Revenue</span>
            <div className="w-8 h-8 rounded-md bg-indigo-50 text-indigo-600 flex items-center justify-center font-bold text-sm">
              ₹
            </div>
          </div>
          <div className="mt-2.5">
            <div className="text-2xl font-bold text-slate-900 tracking-tight font-mono">
              {formatCompactCurrency(overview?.total_revenue)}
            </div>
            <p className="text-xs text-slate-500 mt-1 flex items-center gap-1 font-mono">
              Avg <span className="font-semibold text-slate-800">{formatCurrency(overview?.average_monthly_charges)}/mo</span> · {overview?.average_tenure_months} mo tenure
            </p>
          </div>
        </div>
      </div>

      {/* 2. Primary Charts: Retention Ratio & Contract Churn */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Donut Chart: Churn Ratio */}
        <div className="lg:col-span-5 p-6 rounded-xl bg-white border border-slate-200 shadow-xs flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-bold text-slate-900 tracking-tight">Portfolio Retention Ratio</h3>
            <p className="text-xs text-slate-500 mt-0.5">Ratio of active retained customers vs lost churners.</p>
          </div>

          <div className="h-64 my-2">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={churnPieData}
                  cx="50%"
                  cy="50%"
                  innerRadius={65}
                  outerRadius={92}
                  paddingAngle={3}
                  dataKey="value"
                >
                  {churnPieData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color} stroke="#ffffff" strokeWidth={2} />
                  ))}
                </Pie>
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0];
                      const pct = ((data.value / overview.total_customers) * 100).toFixed(1);
                      return (
                        <div className="p-2.5 rounded-lg bg-slate-900 text-white shadow-lg text-xs space-y-0.5">
                          <p className="font-semibold">{data.name}</p>
                          <p className="text-slate-300 font-mono">
                            {formatNumber(data.value)} customers ({pct}%)
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-2 gap-3 pt-4 border-t border-slate-100">
            <div className="p-2.5 rounded-lg bg-emerald-50/70 border border-emerald-100 flex items-center gap-2.5">
              <div className="w-2.5 h-2.5 rounded-full bg-emerald-500 shrink-0" />
              <div>
                <p className="text-[11px] text-slate-500">Retained</p>
                <p className="text-xs font-bold text-emerald-700">{overview?.retention_rate}%</p>
              </div>
            </div>
            <div className="p-2.5 rounded-lg bg-rose-50/70 border border-rose-100 flex items-center gap-2.5">
              <div className="w-2.5 h-2.5 rounded-full bg-rose-500 shrink-0" />
              <div>
                <p className="text-[11px] text-slate-500">Churned</p>
                <p className="text-xs font-bold text-rose-700">{overview?.churn_rate}%</p>
              </div>
            </div>
          </div>
        </div>

        {/* Bar Chart: Contract-wise Churn Analysis */}
        <div className="lg:col-span-7 p-6 rounded-xl bg-white border border-slate-200 shadow-xs flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-bold text-slate-900 tracking-tight">Contract Term Churn Sensitivity</h3>
              <p className="text-xs text-slate-500 mt-0.5">Customer churn vulnerability drops 15.2x with multi-year commitment terms.</p>
            </div>
            <span className="text-[10px] px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 font-semibold border border-slate-200">
              Primary Driver
            </span>
          </div>

          <div className="h-64 my-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={breakdown?.contracts} margin={{ top: 15, right: 10, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                <XAxis dataKey="Contract" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} />
                <YAxis stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} unit="%" />
                <Tooltip
                  cursor={{ fill: '#f8fafc' }}
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="p-2.5 rounded-lg bg-slate-900 text-white shadow-lg text-xs space-y-1">
                          <p className="font-semibold">{data.Contract}</p>
                          <p className="text-rose-400 font-mono">Churn Rate: {data.churn_rate}%</p>
                          <p className="text-slate-300">Cohort Size: {formatNumber(data.total)}</p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Bar dataKey="churn_rate" name="Churn Rate (%)" fill="#ef4444" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-600 flex items-center justify-between">
            <span>Month-to-month contracts experience <strong className="text-rose-600">42.7%</strong> churn vs <strong className="text-emerald-600">2.8%</strong> for 2-year contracts.</span>
            <span className="text-[11px] font-semibold text-indigo-600">15.2x Lower Risk</span>
          </div>
        </div>
      </div>

      {/* 3. Secondary Analytics: Tenure Cohort Decay & Protective Services */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Tenure Cohort Decay */}
        <div className="lg:col-span-6 p-6 rounded-xl bg-white border border-slate-200 shadow-xs">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-bold text-slate-900 tracking-tight">Tenure Cohort Churn Decay</h3>
              <p className="text-xs text-slate-500 mt-0.5">Churn risk drops sharply after the initial 12-month onboarding cliff.</p>
            </div>
            <Clock size={16} className="text-slate-400" />
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={breakdown?.tenure_cohorts} margin={{ top: 10, right: 10, left: -20, bottom: 5 }}>
                <defs>
                  <linearGradient id="tenureLightGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#ef4444" stopOpacity={0.2} />
                    <stop offset="95%" stopColor="#ef4444" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                <XAxis dataKey="TenureCohort" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} />
                <YAxis stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} unit="%" />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="p-2.5 rounded-lg bg-slate-900 text-white shadow-lg text-xs space-y-1">
                          <p className="font-semibold">{data.TenureCohort}</p>
                          <p className="text-rose-400 font-mono">Churn Rate: {data.churn_rate}%</p>
                          <p className="text-slate-300">Accounts: {formatNumber(data.total)}</p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Area type="monotone" dataKey="churn_rate" stroke="#ef4444" strokeWidth={2.5} fillOpacity={1} fill="url(#tenureLightGrad)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Digital Service Protective Power */}
        <div className="lg:col-span-6 p-6 rounded-xl bg-white border border-slate-200 shadow-xs">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-bold text-slate-900 tracking-tight">Add-On Service Protective Power</h3>
              <p className="text-xs text-slate-500 mt-0.5">Churn rate comparison: Accounts with vs without each digital service.</p>
            </div>
            <ShieldCheck size={16} className="text-emerald-600" />
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={breakdown?.service_comparison} margin={{ top: 10, right: 10, left: -20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                <XAxis dataKey="service" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 12 }} unit="%" />
                <Tooltip
                  cursor={{ fill: '#f8fafc' }}
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="p-2.5 rounded-lg bg-slate-900 text-white shadow-lg text-xs space-y-1">
                          <p className="font-semibold">{data.service}</p>
                          <p className="text-rose-400 font-mono">Without Service: {data.without_service_churn_rate}%</p>
                          <p className="text-emerald-400 font-mono">With Service: {data.with_service_churn_rate}%</p>
                          <p className="text-indigo-300 font-semibold font-mono">Risk Reduction: -{data.risk_reduction}%</p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11, paddingTop: 8 }} />
                <Bar dataKey="without_service_churn_rate" name="Without Service" fill="#f43f5e" radius={[3, 3, 0, 0]} />
                <Bar dataKey="with_service_churn_rate" name="With Service" fill="#10b981" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* 4. Payment Method & Recent Account Evaluations */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Payment Methods */}
        <div className="lg:col-span-5 p-6 rounded-xl bg-white border border-slate-200 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900 tracking-tight">Payment Method Churn Impact</h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-3">Electronic check payers churn at 2.7x the rate of auto-pay customers.</p>

          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={breakdown?.payment_methods}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 60, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" horizontal={false} />
                <XAxis type="number" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} unit="%" />
                <YAxis dataKey="PaymentMethod" type="category" stroke="#94a3b8" tick={{ fill: '#64748b', fontSize: 11 }} width={95} />
                <Tooltip
                  cursor={{ fill: '#f8fafc' }}
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="p-2.5 rounded-lg bg-slate-900 text-white shadow-lg text-xs space-y-1">
                          <p className="font-semibold">{data.PaymentMethod}</p>
                          <p className="text-rose-400 font-mono">Churn Rate: {data.churn_rate}%</p>
                          <p className="text-slate-300">Cohort: {formatNumber(data.total)}</p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Bar dataKey="churn_rate" name="Churn Rate (%)" fill="#6366f1" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Recent Evaluated Customers Table (Clean, Non-Technical) */}
        <div className="lg:col-span-7 p-6 rounded-xl bg-white border border-slate-200 shadow-xs flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-bold text-slate-900 tracking-tight">Recent Customer Assessments</h3>
              <p className="text-xs text-slate-500">Live evaluation feed of customer risk scores.</p>
            </div>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">
              {recentPredictions.length} Recent Records
            </span>
          </div>

          <div className="mt-3 overflow-x-auto">
            {recentPredictions?.length === 0 ? (
              <div className="h-52 flex flex-col items-center justify-center text-slate-400 text-xs border border-dashed border-slate-200 rounded-lg">
                <Activity size={24} className="text-slate-300 mb-1.5" />
                <p className="font-medium">No recent customer assessments found.</p>
                <p className="text-[11px] text-slate-400">Run a prediction in the "Real-Time Prediction" tab to evaluate accounts.</p>
              </div>
            ) : (
              <table className="w-full text-left text-xs text-slate-600">
                <thead className="bg-slate-50 text-slate-500 uppercase tracking-wider font-semibold border-b border-slate-200">
                  <tr>
                    <th className="py-2.5 px-3">Customer ID</th>
                    <th className="py-2.5 px-3">Status</th>
                    <th className="py-2.5 px-3">Probability</th>
                    <th className="py-2.5 px-3">Risk Tier</th>
                    <th className="py-2.5 px-3">Primary Driver</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {recentPredictions.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-50/80 transition-colors">
                      <td className="py-2 px-3 font-mono font-medium text-slate-800">
                        {row.customer_id}
                      </td>
                      <td className="py-2 px-3">
                        <span
                          className={`inline-flex px-2 py-0.2 rounded-full font-semibold text-[10px] ${
                            row.churn_prediction === 1
                              ? 'bg-rose-50 text-rose-700 border border-rose-200'
                              : 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                          }`}
                        >
                          {row.churn_label}
                        </span>
                      </td>
                      <td className="py-2 px-3 font-mono font-bold text-slate-900">
                        {(row.churn_probability * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-3 font-medium text-slate-700">
                        {row.risk_level}
                      </td>
                      <td className="py-2 px-3 text-slate-500 truncate max-w-xs">
                        {row.top_driver}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="pt-2 text-right">
            <span className="text-[11px] text-slate-400">
              Evaluations synchronized in real-time
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
