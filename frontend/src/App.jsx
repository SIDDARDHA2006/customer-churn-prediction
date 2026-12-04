import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Navbar from './components/Navbar';
import DashboardPage from './pages/DashboardPage';
import PredictionPage from './pages/PredictionPage';
import BatchPredictionPage from './pages/BatchPredictionPage';
import ModelPerformancePage from './pages/ModelPerformancePage';
import ExplainabilityPage from './pages/ExplainabilityPage';
import SettingsPage from './pages/SettingsPage';
import { api } from './services/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  // Background health monitoring continues quietly without cluttering the UI
  useEffect(() => {
    const checkBackgroundHealth = async () => {
      try {
        await api.getHealth();
      } catch (_) {
        // Silently handled in background
      }
    };
    checkBackgroundHealth();
    const interval = setInterval(checkBackgroundHealth, 30000);
    return () => clearInterval(interval);
  }, []);

  const handleRefresh = async () => {
    setIsRefreshing(true);
    setRefreshKey((k) => k + 1);
    setTimeout(() => setIsRefreshing(false), 500);
  };

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 font-sans selection:bg-indigo-500 selection:text-white">
      {/* Clean Minimal Sidebar */}
      <Sidebar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
      />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        <Navbar
          activeTab={activeTab}
          onRefresh={handleRefresh}
          isRefreshing={isRefreshing}
        />

        <main className="flex-1 overflow-y-auto">
          {activeTab === 'dashboard' && <DashboardPage key={refreshKey} />}
          {activeTab === 'predict' && <PredictionPage key={refreshKey} />}
          {activeTab === 'batch' && <BatchPredictionPage key={refreshKey} />}
          {activeTab === 'performance' && <ModelPerformancePage key={refreshKey} />}
          {activeTab === 'explainability' && <ExplainabilityPage key={refreshKey} />}
          {activeTab === 'settings' && <SettingsPage key={refreshKey} />}
        </main>
      </div>
    </div>
  );
}
