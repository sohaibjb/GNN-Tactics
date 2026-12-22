import { ArrowRight, ChartNoAxesColumn, CirclePause, Move } from 'lucide-react'
import { Field } from './Pitch'
import './what-if.css'

function ExampleMove() {
  const attackers = [[2, -6, -22], [8, 6, -5], [9, 31, 3], [7, 23, -13], [6, -4, 12], [11, 21, 18]]
  const defenders = [[4, 31, -7], [5, 35, 9], [3, 26, -19], [6, 14, -1], [8, 12, 12], [2, 31, 21], [1, 49, 0]]
  return <figure className="example-move">
    <svg viewBox="-14 -32 70 59" role="img" aria-label="Illustration of number 2 in cream moving up the wing to the highlighted position">
      <Field/>
      <path d="M-3 -22 Q5 -26 14 -24" stroke="#ffed99" strokeWidth=".55" strokeDasharray="1.3 1" fill="none" markerEnd="url(#tip)"/>
      <circle cx="18" cy="-23.5" r="2.8" fill="#ffed99" fillOpacity=".2" stroke="#ffed99" strokeWidth=".36" strokeDasharray=".9 .5"/>
      <g stroke="white" strokeWidth=".22" strokeOpacity=".55" fill="none">
        <path d="M-6 -22 6 -5 23 -13 31 3 21 18 -4 12 6 -5 31 3"/>
      </g>
      {[attackers, defenders].map((team, side) => <g key={side}>
        {team.map(([number, x, y]) => <g key={number} transform={`translate(${x} ${y})`}>
          <circle r="2.16" fill={side ? '#365c41' : '#fbf8ea'}/>
          <text fill={side ? '#fbf8ea' : '#12241a'} textAnchor="middle" y=".72" fontSize="2" fontWeight="600">{number}</text>
        </g>)}
      </g>)}
      <circle cx="8.6" cy="-7.1" r=".96" fill="#c6da6e" stroke="#1a2823" strokeWidth=".15"/>
    </svg>
    <figcaption>Example move · The fullback in cream pushes up the wing.</figcaption>
  </figure>
}

export function WhatIf() {
  return <main className="wrap what-if">
    <div className="intro">
      <div>
        <h1>What if</h1>
        <p>See how moving a player could change the model’s reading of an attack.</p>
      </div>
      <span className="development">Under development</span>
    </div>
    <section className="panel preview">
      <div className="plan">
        <h2>What if the fullback pushed forward?</h2>
        <p>Here’s how you’ll be able to test that idea with a real match clip.</p>
        <ol>
          <li><CirclePause/><div><h3>Pause a replay</h3><p>Pick a moment from a SkillCorner match and keep the original positions for comparison.</p></div></li>
          <li><Move/><div><h3>Move a player</h3><p>Drag the fullback up the wing on a copy of the pitch. The graph will update to show the new connections between players.</p></div></li>
          <li><ChartNoAxesColumn/><div><h3>Compare predictions</h3><p>See the model’s attacking phase probabilities before and after the move. Those estimates can’t tell you whether the team would have scored.</p></div></li>
        </ol>
        <a href="#replay">Open match replay <ArrowRight size={17}/></a>
      </div>
      <ExampleMove/>
    </section>
  </main>
}
