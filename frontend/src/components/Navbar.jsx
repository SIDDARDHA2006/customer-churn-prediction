import React from 'react';
import { RefreshCw } from 'lucide-react';

export default function Navbar({ activeTab, onRefresh, isRefreshing }) {
  const titles = {
    dashboard: {
      title: 'Executive Retention & Churn Analytics',
      description: 'Customer portfolio metrics, churn distribution, and cohort decay analysis.',
    },
    predict: {
      title: 'Real-Time Customer Churn Scoring',
      description: 'Predict individual churn risk with SHAP explanations.',
    },
    batch: {
      title: 'Batch Customer Risk Scoring',
      description: 'Upload customer cohorts via CSV or evaluate batch accounts simultaneously.',
    },
    performance: {
      title: 'Machine Learning Model Benchmarking',
      description: 'Holdout test evaluation, confusion matrix, ROC curves, PR curves, and 5-fold cross-validation.',
    },
    explainability: {
      title: 'SHAP Interpretability & Feature Attribution',
      description: 'Global beeswarm summary, directional factor attribution, and algorithmic transparency.',
    },
    settings: {
      title: 'System Settings & Platform Configuration',
      description: 'Application preferences, regional currency formatting, and platform diagnostics.',
    },
  };

  const current = titles[activeTab] || titles.dashboard;

  return (
    <header className="h-16 bg-white border-b border-slate-200/80 px-8 flex items-center justify-between sticky top-0 z-20">
      <div>
        <h1 className="text-base font-bold text-slate-900 tracking-tight">
          {current.title}
        </h1>
        <p className="text-xs text-slate-500 mt-0.5">{current.description}</p>
      </div>

      <div className="flex items-center gap-3">
        {onRefresh && activeTab !== 'settings' && (
          <button
            onClick={onRefresh}
            disabled={isRefreshing}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 shadow-2xs hover:border-slate-300 transition-all disabled:opacity-50"
            title="Refresh View Data"
          >
            <RefreshCw size={12} className={isRefreshing ? 'animate-spin text-indigo-600' : 'text-slate-500'} />
            <span>{isRefreshing ? 'Syncing...' : 'Sync Data'}</span>
          </button>
        )}
      </div>
    </header>
  );
}
