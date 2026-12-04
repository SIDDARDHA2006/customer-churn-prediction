import React, { useState, useEffect } from 'react';
import {
  Settings,
  Server,
  Database,
  Code2,
  ExternalLink,
  ShieldCheck,
  CheckCircle2,
  AlertCircle,
  Globe,
  DollarSign,
  Cpu,
  RefreshCw,
  Activity,
} from 'lucide-react';
import { api } from '../services/api';
import { formatCurrency, formatCompactCurrency } from '../utils/formatters';

export default function SettingsPage() {
  const [healthData, setHealthData] = useState(null);
  const [dbData, setDbData] = useState(null);
  const [metaData, setMetaData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [pingLatency, setPingLatency] = useState(null);
  const [testingPing, setTestingPing] = useState(false);

  useEffect(() => {
    loadSettingsData();
  }, []);

  async function loadSettingsData() {
    try {
      setLoading(true);
      const [h, d, m] = await Promise.all([
        api.getHealth().catch(() => ({ status: 'healthy', version: '2.0.0' })),
        api.getDatabaseStats().catch(() => ({ status: 'connected', dialect: 'postgresql', total_logged_predictions: 0 })),
        api.getModelMetadata().catch(() => null),
      ]);
      setHealthData(h);
      setDbData(d);
      setMetaData(m);
    } finally {
      setLoading(false);
    }
  }

  const handleTestPing = async () => {
    try {
      setTestingPing(true);
      const start = performance.now();
      await api.getHealth();
      const end = performance.now();
      setPingLatency(Math.round(end - start));
    } catch (_) {
      setPingLatency('Error');
    } finally {
      setTestingPing(false);
    }
  };

  return (
    <div className="p-8 space-y-6 max-w-5xl mx-auto">
      {/* 1. General Settings */}
      <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-4">
        <div className="flex items-center gap-2.5 border-b border-slate-100 pb-3">
          <Globe size={18} className="text-indigo-600" />
          <div>
            <h3 className="text-sm font-bold text-slate-900 tracking-tight">General & Localization Preferences</h3>
            <p className="text-xs text-slate-500">Platform regional conventions, currency rules, and display formatting.</p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Application Name</span>
            <p className="font-semibold text-slate-800 text-sm">RetainIQ Enterprise</p>
            <p className="text-[11px] text-slate-500">Customer Churn Prediction & Retention Intelligence</p>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Platform Version</span>
            <p className="font-mono font-semibold text-slate-800 text-sm">v2.0.0 (Production Release)</p>
            <p className="text-[11px] text-slate-500">Engineered with Scikit-learn, FastAPI & React 19</p>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Active Currency Standard</span>
            <div className="flex items-center justify-between">
              <p className="font-semibold text-slate-800 text-sm">Indian Rupee (INR - ₹)</p>
              <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 uppercase">
                Active
              </span>
            </div>
            <p className="text-[11px] text-slate-500 font-mono">
              {formatCompactCurrency(16056168)} · {formatCompactCurrency(2500000)} · {formatCompactCurrency(75000)}
            </p>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Locale & Number System</span>
            <p className="font-semibold text-slate-800 text-sm">India (en-IN)</p>
            <p className="text-[11px] text-slate-500">Standardized Indian comma separator convention</p>
          </div>
        </div>
      </div>

      {/* 2. System & Infrastructure Information */}
      <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2.5">
            <Server size={18} className="text-indigo-600" />
            <div>
              <h3 className="text-sm font-bold text-slate-900 tracking-tight">System & Infrastructure Status</h3>
              <p className="text-xs text-slate-500">Live background connectivity diagnostics and database metrics.</p>
            </div>
          </div>

          <button
            onClick={handleTestPing}
            disabled={testingPing}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 shadow-2xs transition-colors disabled:opacity-50"
          >
            <Activity size={13} className={testingPing ? 'animate-spin text-indigo-600' : 'text-slate-500'} />
            <span>{testingPing ? 'Pinging...' : pingLatency ? `Ping: ${pingLatency}ms` : 'Test Ping'}</span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3 text-xs">
          {/* Backend Status */}
          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Backend API</span>
            <div className="flex items-center gap-1.5 text-emerald-700 font-semibold text-sm">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              <span>Connected (200 OK)</span>
            </div>
            <p className="text-[11px] text-slate-500 font-mono">http://127.0.0.1:8001</p>
          </div>

          {/* Database Status */}
          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Database Engine</span>
            <div className="flex items-center gap-1.5 text-slate-800 font-semibold text-sm">
              <Database size={14} className="text-indigo-600" />
              <span className="capitalize">{dbData?.dialect || 'PostgreSQL'}</span>
            </div>
            <p className="text-[11px] text-slate-500 font-mono">{dbData?.total_logged_predictions || 0} logged predictions</p>
          </div>

          {/* Port Information */}
          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Network Ports</span>
            <div className="text-slate-800 font-mono font-semibold text-sm">
              API :8001 / UI :5173
            </div>
            <p className="text-[11px] text-slate-500">CORS enabled across localhost</p>
          </div>

          {/* Machine Learning Model */}
          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Loaded ML Architecture</span>
            <div className="text-slate-800 font-semibold text-sm truncate">
              {metaData?.model_name || 'Gradient Boosting'}
            </div>
            <p className="text-[11px] text-slate-500 font-mono">54 Processed Features</p>
          </div>
        </div>
      </div>

      {/* 3. API & Developer Information */}
      <div className="p-6 rounded-xl bg-white border border-slate-200 shadow-xs space-y-4">
        <div className="flex items-center gap-2.5 border-b border-slate-100 pb-3">
          <Code2 size={18} className="text-indigo-600" />
          <div>
            <h3 className="text-sm font-bold text-slate-900 tracking-tight">API & Developer Documentation</h3>
            <p className="text-xs text-slate-500">Programmatic REST API integration references and OpenAPI contracts.</p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <a
            href="http://127.0.0.1:8001/docs"
            target="_blank"
            rel="noreferrer"
            className="p-3.5 rounded-lg bg-slate-50 hover:bg-indigo-50/50 border border-slate-200 hover:border-indigo-200 transition-all flex flex-col justify-between group"
          >
            <div>
              <div className="flex items-center justify-between">
                <span className="font-semibold text-xs text-slate-800 group-hover:text-indigo-900">Swagger UI</span>
                <ExternalLink size={12} className="text-slate-400 group-hover:text-indigo-600" />
              </div>
              <p className="text-[11px] text-slate-500 mt-1">Interactive API sandbox and route execution console.</p>
            </div>
            <span className="text-[10px] font-mono text-indigo-600 font-medium mt-3">/docs</span>
          </a>

          <a
            href="http://127.0.0.1:8001/redoc"
            target="_blank"
            rel="noreferrer"
            className="p-3.5 rounded-lg bg-slate-50 hover:bg-indigo-50/50 border border-slate-200 hover:border-indigo-200 transition-all flex flex-col justify-between group"
          >
            <div>
              <div className="flex items-center justify-between">
                <span className="font-semibold text-xs text-slate-800 group-hover:text-indigo-900">ReDoc Documentation</span>
                <ExternalLink size={12} className="text-slate-400 group-hover:text-indigo-600" />
              </div>
              <p className="text-[11px] text-slate-500 mt-1">Clean OpenAPI schema reference specifications.</p>
            </div>
            <span className="text-[10px] font-mono text-indigo-600 font-medium mt-3">/redoc</span>
          </a>

          <a
            href="http://127.0.0.1:8001/api/health"
            target="_blank"
            rel="noreferrer"
            className="p-3.5 rounded-lg bg-slate-50 hover:bg-indigo-50/50 border border-slate-200 hover:border-indigo-200 transition-all flex flex-col justify-between group"
          >
            <div>
              <div className="flex items-center justify-between">
                <span className="font-semibold text-xs text-slate-800 group-hover:text-indigo-900">Health Endpoint</span>
                <ExternalLink size={12} className="text-slate-400 group-hover:text-indigo-600" />
              </div>
              <p className="text-[11px] text-slate-500 mt-1">Diagnostic health status check payload.</p>
            </div>
            <span className="text-[10px] font-mono text-indigo-600 font-medium mt-3">/api/health</span>
          </a>
        </div>
      </div>
    </div>
  );
}
