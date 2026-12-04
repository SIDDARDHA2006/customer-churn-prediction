/**
 * Centralized Axios API client for RetainIQ Enterprise Churn Intelligence.
 * Configured for direct connectivity to FastAPI on http://127.0.0.1:8001 and Vite proxy fallback.
 */
import axios from 'axios';

// Determine the most reliable backend API base URL
const getBaseURL = () => {
  if (import.meta.env.VITE_API_URL) {
    return import.meta.env.VITE_API_URL;
  }
  // When running on standard frontend dev ports (5173/5174/5175/3000), target FastAPI at port 8001 directly
  if (typeof window !== 'undefined' && window.location.port !== '8001') {
    return 'http://127.0.0.1:8001';
  }
  return '';
};

export const apiClient = axios.create({
  baseURL: getBaseURL(),
  timeout: 15000,
  headers: {
    'Content-Type': 'application/json',
    Accept: 'application/json',
  },
});

// Request Interceptor
apiClient.interceptors.request.use(
  (config) => {
    // Add timestamp to prevent caching on GET requests
    if (config.method === 'get') {
      config.params = { ...config.params, _t: Date.now() };
    }
    return config;
  },
  (error) => Promise.reject(error)
);

// Response Interceptor for normalized error extraction
apiClient.interceptors.response.use(
  (response) => response.data,
  (error) => {
    let message = 'An unexpected error occurred';

    if (error.response) {
      // Backend responded with an error code (4xx, 5xx)
      const data = error.response.data;
      message = data?.detail || data?.message || data?.error || `Server Error (${error.response.status})`;
      if (typeof message === 'object') {
        message = JSON.stringify(message);
      }
    } else if (error.request) {
      // Network failure / connection refused
      message =
        'Backend service unreachable at http://127.0.0.1:8001. Ensure the FastAPI server is running.';
    } else {
      message = error.message;
    }

    const enhancedError = new Error(message);
    enhancedError.status = error.response?.status;
    enhancedError.originalError = error;
    return Promise.reject(enhancedError);
  }
);

export const api = {
  // System & Database Health
  getHealth: () => apiClient.get('/api/health'),
  getDatabaseStats: () => apiClient.get('/api/database/stats'),
  getRecentPredictions: (limit = 20) => apiClient.get(`/api/database/predictions?limit=${limit}`),

  // Executive Dashboard Analytics
  getOverview: () => apiClient.get('/api/analytics/overview'),
  getBreakdown: () => apiClient.get('/api/analytics/breakdown'),
  getDatasetSamples: (n = 25) => apiClient.get(`/api/analytics/samples?n=${n}`),

  // Predictions
  predictSingle: (customerData) => apiClient.post('/api/predict', customerData),
  predictBatch: (customersList) => apiClient.post('/api/predict/batch', { customers: customersList }),
  getSampleArchetypes: () => apiClient.get('/api/predict/samples'),

  // Model Evaluation & Performance
  getModelPerformance: () => apiClient.get('/api/model/performance'),
  getModelComparison: () => apiClient.get('/api/model/comparison'),
  getShapGlobal: () => apiClient.get('/api/model/shap'),
  getModelMetadata: () => apiClient.get('/api/model/metadata'),
};
