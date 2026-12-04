import React from 'react';
import {
  LayoutDashboard,
  UserCheck,
  Users,
  Activity,
  BrainCircuit,
  Settings,
} from 'lucide-react';

export default function Sidebar({ activeTab, setActiveTab }) {
  const navItems = [
    {
      id: 'dashboard',
      label: 'Executive Dashboard',
      subtitle: 'Portfolio retention & cohorts',
      icon: LayoutDashboard,
    },
    {
      id: 'predict',
      label: 'Real-Time Prediction',
      subtitle: 'Single customer scoring & SHAP',
      icon: UserCheck,
    },
    {
      id: 'batch',
      label: 'Batch Risk Scoring',
      subtitle: 'CSV upload & cohort evaluation',
      icon: Users,
    },
    {
      id: 'performance',
      label: 'Model Performance',
      subtitle: 'ROC, PR curves & Confusion',
      icon: Activity,
    },
    {
      id: 'explainability',
      label: 'SHAP Explainability',
      subtitle: 'Global & local feature attribution',
      icon: BrainCircuit,
    },
    {
      id: 'settings',
      label: 'Settings',
      subtitle: 'Preferences & system info',
      icon: Settings,
    },
  ];

  return (
    <aside className="w-68 bg-white border-r border-slate-200 flex flex-col justify-between shrink-0 h-screen sticky top-0 shadow-[1px_0_4px_rgba(0,0,0,0.02)]">
      <div>
        {/* Brand Header */}
        <div className="p-5 border-b border-slate-100 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-slate-900 flex items-center justify-center text-white font-black text-lg shadow-sm">
              R
            </div>
            <div>
              <div className="font-bold text-sm tracking-tight text-slate-900 flex items-center gap-1.5">
                RetainIQ
                <span className="text-[10px] font-semibold uppercase px-1.5 py-0.2 rounded bg-indigo-50 text-indigo-700 border border-indigo-200/60">
                  Enterprise
                </span>
              </div>
              <p className="text-[11px] text-slate-500 font-medium">Customer Retention Platform</p>
            </div>
          </div>
        </div>

        {/* Navigation Section */}
        <div className="p-3 space-y-1">
          <div className="px-3 py-1.5 text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Platform Modules
          </div>
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-left transition-all duration-150 group relative text-sm ${
                  isActive
                    ? 'bg-indigo-50/80 text-indigo-950 font-semibold border border-indigo-200/80 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100/70 border border-transparent'
                }`}
              >
                <Icon
                  size={18}
                  className={isActive ? 'text-indigo-600' : 'text-slate-400 group-hover:text-slate-700 transition-colors'}
                />
                <div className="overflow-hidden">
                  <div className="truncate leading-tight">{item.label}</div>
                  <div className={`text-[11px] truncate ${isActive ? 'text-indigo-600/80' : 'text-slate-400'}`}>
                    {item.subtitle}
                  </div>
                </div>
                {isActive && (
                  <div className="absolute right-2.5 w-1.5 h-1.5 rounded-full bg-indigo-600" />
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Clean Minimal Enterprise Footer */}
      <div className="p-4 border-t border-slate-100 bg-slate-50/40">
        <div className="flex items-center justify-between text-xs text-slate-400 px-1">
          <span className="font-medium text-slate-500">RetainIQ v2.0</span>
          <span>INR (₹) · en-IN</span>
        </div>
      </div>
    </aside>
  );
}
