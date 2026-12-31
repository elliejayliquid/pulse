/** localStorage that shrugs when the browser blocks it or it's full. */
export const storage = {
  get(key: string): string | null {
    try { return localStorage.getItem(key) } catch { return null }
  },
  set(key: string, value: string) {
    try { localStorage.setItem(key, value) } catch { /* it just isn't remembered */ }
  },
}
