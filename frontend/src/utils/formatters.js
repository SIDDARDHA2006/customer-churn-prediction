/**
 * Centralized formatting utility for RetainIQ.
 * Standardized on Indian Currency (INR - ₹) and en-IN locale.
 * Implements standard Indian numbering system: Lakh (₹1,00,000) and Crore (₹1,00,00,000).
 */

// Format numbers as Indian Rupees (INR - ₹) with full precision using en-IN locale convention
export const formatCurrency = (amount, maximumFractionDigits = 2) => {
  if (amount === null || amount === undefined || isNaN(amount)) {
    return '₹0.00';
  }
  const numericAmount = typeof amount === 'string' ? parseFloat(amount) : amount;
  return new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    minimumFractionDigits: 2,
    maximumFractionDigits,
  }).format(numericAmount);
};

/**
 * Compact Indian Currency formatter following exact Indian financial rules:
 * - Below ₹1,00,000: Full amount with Indian comma separators (e.g. ₹75,000, ₹12,500, ₹79.85)
 * - Above ₹1,00,000 and below ₹1,00,00,000: Lakh formatting (e.g. ₹25 Lakh, ₹8.5 Lakh)
 * - Above ₹1,00,00,000: Crore formatting (e.g. ₹1.61 Cr, ₹2.5 Cr)
 */
export const formatCompactCurrency = (amount) => {
  if (amount === null || amount === undefined || isNaN(amount)) {
    return '₹0';
  }
  const numericAmount = typeof amount === 'string' ? parseFloat(amount) : amount;
  const absAmount = Math.abs(numericAmount);
  const sign = numericAmount < 0 ? '-' : '';

  // Above ₹1,00,00,000 -> Crore formatting (₹1.61 Cr)
  if (absAmount >= 10000000) {
    const crVal = absAmount / 10000000;
    const formatted = crVal % 1 === 0 ? crVal.toString() : crVal.toFixed(2).replace(/\.?0+$/, '');
    return `${sign}₹${formatted} Cr`;
  }

  // Above ₹1,00,000 and below ₹1,00,00,000 -> Lakh formatting (₹8.5 Lakh, ₹25 Lakh)
  if (absAmount >= 100000) {
    const lakhVal = absAmount / 100000;
    const formatted = lakhVal % 1 === 0 ? lakhVal.toString() : lakhVal.toFixed(2).replace(/\.?0+$/, '');
    return `${sign}₹${formatted} Lakh`;
  }

  // Below ₹1,00,000 -> Full amount using Indian comma grouping (₹75,000, ₹12,500, ₹79.85)
  const isFractional = absAmount % 1 !== 0;
  const formatted = new Intl.NumberFormat('en-IN', {
    minimumFractionDigits: isFractional ? 2 : 0,
    maximumFractionDigits: 2,
  }).format(absAmount);
  return `${sign}₹${formatted}`;
};

// Format standard numbers using Indian numbering system (e.g. 1,00,000 and 1,00,00,000)
export const formatNumber = (num) => {
  if (num === null || num === undefined || isNaN(num)) {
    return '0';
  }
  return new Intl.NumberFormat('en-IN').format(num);
};

// Format percentage values
export const formatPercent = (val, decimals = 1) => {
  if (val === null || val === undefined || isNaN(val)) {
    return '0.0%';
  }
  return `${Number(val).toFixed(decimals)}%`;
};
