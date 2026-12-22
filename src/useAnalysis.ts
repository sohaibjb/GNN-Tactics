import { useEffect, useRef, useState } from 'react'
import type { Prediction, TestResults } from './inference'
import type { Node } from './graph'

export function useAnalysis(nodes: Node[]) {
  const [prediction, setPrediction] = useState<Prediction>()
  const [results, setResults] = useState<TestResults>()
  const [failed, setFailed] = useState(false)
  const [attempt, retry] = useState(0)
  const request = useRef<(nodes: Node[]) => void>(() => {})

  useEffect(() => {
    const worker = new Worker(new URL('./analysis.worker.ts', import.meta.url), { type: 'module' })
    let busy = true
    let pending: Node[] | undefined
    function fail() {
      setFailed(true)
      worker.terminate()
    }
    worker.onerror = fail
    worker.onmessage = ({ data }) => {
      if (data.failed) return fail()
      if (data.ready) setResults(data.results)
      if (data.result) setPrediction(data.result)
      busy = false
      if (pending) request.current(pending)
    }
    // During drags process only the newest pending position after each pass.
    request.current = next => {
      if (busy) {
        pending = next
      } else {
        busy = true
        pending = undefined
        worker.postMessage(next)
      }
    }
    return () => worker.terminate()
  }, [attempt])

  useEffect(() => request.current(nodes), [nodes, attempt])

  return { prediction, results, failed, restart: () => {
    setFailed(false)
    setPrediction(undefined)
    retry(n => n + 1)
  } }
}
