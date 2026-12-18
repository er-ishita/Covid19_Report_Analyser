// Tiny client for the FastAPI inference backend.
//
// The backend URL is resolved in this order:
//   1. window.__COVID_API__   (set at runtime by any host, optional)
//   2. import.meta.env.VITE_API_BASE_URL
//   3. http://localhost:8000  (local dev fallback)
export const DEFAULT_API_URL = 'http://localhost:8000'

export function getApiBase() {
  if (typeof window !== 'undefined' && window.__COVID_API__) {
    return window.__COVID_API__.replace(/\/+$/, '')
  }
  const fromEnv = import.meta.env?.VITE_API_BASE_URL
  if (fromEnv) return fromEnv.replace(/\/+$/, '')
  return DEFAULT_API_URL
}

/**
 * Upload a chest X-ray to the backend and get predictions for one or both models.
 * @param {File} file
 * @param {'both'|'cnn'|'vit'} model
 */
export async function predict(file, model = 'both', apiBase = getApiBase()) {
  const form = new FormData()
  form.append('file', file)
  form.append('model', model)

  const res = await fetch(`${apiBase}/api/predict`, {
    method: 'POST',
    body: form,
  })

  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`
    try {
      const body = await res.json()
      if (body.detail) detail = body.detail
    } catch {
      // non-JSON error body — keep the generic message
    }
    throw new Error(detail)
  }

  return res.json()
}
