const INDIAN_PLATE_PATTERN = /^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$/
const BHARAT_SERIES_PATTERN = /^\d{2}BH\d{4}[A-Z]{1,2}$/
const UK_PLATE_PATTERN = /^[A-Z]{2}\d{2}[A-Z]{3}$/

export function inferCaptureCountry(plateNumber) {
  const plate = String(plateNumber || '').replace(/[^A-Z0-9]/gi, '').toUpperCase()
  if (INDIAN_PLATE_PATTERN.test(plate) || BHARAT_SERIES_PATTERN.test(plate)) return 'India'
  if (UK_PLATE_PATTERN.test(plate)) return 'United Kingdom'
  return ''
}
